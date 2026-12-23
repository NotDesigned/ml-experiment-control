//! Build a dataset tree from verified parts.
use super::*;

/// The destination root must be initialized explicitly before entering this
/// function. Missing/corrupt roots are not bootstrapped or repaired on a retry.
pub fn materialize(
    config: &Config,
    cancelled: &AtomicBool,
    progress: &mut dyn FnMut(&Progress) -> io::Result<()>,
) -> Result<Receipt> {
    config
        .validate()
        .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    let deadline = Instant::now() + Duration::from_secs(config.timeout_seconds);
    let store = Store::open(StoreConfig {
        root: config.root.clone().into(),
        target: config.target.clone(),
    })
    .map_err(io_error)?;
    let request = config
        .request(Command::Begin {
            definition: config.definition.clone(),
        })
        .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    let mut state = store
        .handle(&request, &[], cancelled)
        .map_err(io_error)?
        .state;
    let resumed = state.parts.len() as u64;
    let run = |state: &mut datasets::State,
               progress: &mut dyn FnMut(&Progress) -> io::Result<()>|
     -> Result<Receipt> {
        emit(
            config,
            Some(state),
            Stage::Initializing,
            resumed,
            None,
            progress,
        )?;
        if state.ready.is_none() {
            let reader = Reader::open(config)?;
            let count = config
                .definition
                .part_count()
                .map_err(|_| failed("PART_IDENTITY_INVALID"))?;
            for number in 0..count {
                if state.parts.contains_key(&number) {
                    continue;
                }
                emit(
                    config,
                    Some(state),
                    Stage::Downloading,
                    resumed,
                    None,
                    progress,
                )?;
                let bytes = config
                    .definition
                    .part_size(number)
                    .map_err(|_| failed("PART_IDENTITY_INVALID"))?;
                let offset = number
                    .checked_mul(ml_exp_core::multipart::PART_BYTES)
                    .ok_or_else(|| failed("PART_IDENTITY_INVALID"))?;
                let payload = reader.part(
                    offset,
                    bytes as usize,
                    config.definition.archive_bytes,
                    deadline,
                    cancelled,
                )?;
                if cancelled.load(Ordering::Relaxed) || Instant::now() >= deadline {
                    return Err(failed("CANCELLED_OR_TIMEOUT"));
                }
                let request = config
                    .request(Command::Part {
                        asset_id: config.definition.asset_id(),
                        number,
                        sha256: format!("{:x}", Sha256::digest(&payload)),
                        bytes,
                    })
                    .map_err(|_| failed("PART_IDENTITY_INVALID"))?;
                *state = store
                    .handle(&request, &payload, cancelled)
                    .map_err(io_error)?
                    .state;
                emit(
                    config,
                    Some(state),
                    Stage::Downloading,
                    resumed,
                    None,
                    progress,
                )?;
            }
        }
        emit(
            config,
            Some(state),
            Stage::Verifying,
            resumed,
            None,
            progress,
        )?;
        if cancelled.load(Ordering::Relaxed) || Instant::now() >= deadline {
            return Err(failed("CANCELLED_OR_TIMEOUT"));
        }
        let request = config
            .request(Command::Complete {
                asset_id: config.definition.asset_id(),
            })
            .map_err(|_| failed("DATASET_IDENTITY_INVALID"))?;
        *state = store
            .handle(&request, &[], cancelled)
            .map_err(io_error)?
            .state;
        let receipt = state
            .ready
            .clone()
            .ok_or_else(|| failed("READY_RECEIPT_MISSING"))?;
        emit(config, Some(state), Stage::Ready, resumed, None, progress)?;
        Ok(receipt)
    };
    match run(&mut state, progress) {
        Ok(receipt) => Ok(receipt),
        Err(error) => {
            let _ = emit(
                config,
                Some(&state),
                Stage::Failed,
                resumed,
                Some(error.code),
                progress,
            );
            Err(error)
        }
    }
}

pub fn initialize(config: &Config) -> Result<()> {
    config
        .validate()
        .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    Store::initialize(StoreConfig {
        root: config.root.clone().into(),
        target: config.target.clone(),
    })
    .map_err(io_error)
}

pub fn load(path: &Path) -> Result<Config> {
    let bytes =
        ml_exp_io::read_private(path, datasets::MAX_METADATA as u64, true).map_err(io_error)?;
    let config: Config = serde_json::from_value(serde_json::Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?,
    ))
    .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    config
        .validate()
        .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    Ok(config)
}

/// Build-machine staging only: stream an immutable archive to a new owned
/// file, then verify the complete archive and every declared member. The API
/// host never receives this file and no dataset tree is materialized here.
pub fn bundle(config: &Config, output: &Path, cancelled: &AtomicBool) -> Result<()> {
    config
        .validate()
        .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?;
    let parent = Directory::open(
        output
            .parent()
            .ok_or_else(|| failed("SOURCE_PATH_INVALID"))?,
        false,
    )
    .map_err(io_error)?;
    let name = output
        .file_name()
        .ok_or_else(|| failed("SOURCE_PATH_INVALID"))?;
    if parent.entry_exists(name).map_err(io_error)? {
        return Err(failed("BUNDLE_DESTINATION_EXISTS"));
    }
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|_| failed("BUNDLE_STORAGE_UNAVAILABLE"))?;
    let temporary = std::ffi::OsString::from(format!(
        ".native-data-{:032x}.partial",
        u128::from_be_bytes(random)
    ));
    if parent.capacity().map_err(io_error)?.available_bytes
        < config
            .definition
            .archive_bytes
            .checked_add(1024 * 1024 * 1024)
            .ok_or_else(|| failed("BUNDLE_STORAGE_INSUFFICIENT"))?
    {
        return Err(failed("BUNDLE_STORAGE_INSUFFICIENT"));
    }
    let mut file = parent.create_new_regular(&temporary).map_err(io_error)?;
    let result = (|| {
        let source = Reader::open(config)?;
        let end = Instant::now() + Duration::from_secs(config.timeout_seconds);
        for part in 0..config
            .definition
            .part_count()
            .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))?
        {
            let bytes = source.part(
                part * ml_exp_core::multipart::PART_BYTES,
                config
                    .definition
                    .part_size(part)
                    .map_err(|_| failed("IMPORT_CONFIGURATION_INVALID"))? as usize,
                config.definition.archive_bytes,
                end,
                cancelled,
            )?;
            file.write_all(&bytes).map_err(io_error)?;
        }
        file.sync_all().map_err(io_error)?;
        file.seek(SeekFrom::Start(0)).map_err(io_error)?;
        ml_exp_io::artifacts::verify_data_stream(&mut file, &config.definition)
            .map_err(io_error)?;
        parent
            .publish_regular_as(&temporary, name)
            .map_err(io_error)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = parent.remove_staged_regular(&temporary);
    }
    result
}
