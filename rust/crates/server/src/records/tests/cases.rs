//! Every import case.
use super::*;

pub(super) fn import_cases() -> Vec<ImportCase> {
    vec![
        ImportCase {
            label: "no files at all",
            files: vec![],
            records: 0,
            invalid_lines: 0,
            rows: vec![],
        },
        ImportCase {
            label: "an empty file",
            files: vec![("metrics.jsonl", b"".to_vec())],
            records: 0,
            invalid_lines: 0,
            rows: vec![],
        },
        ImportCase {
            label: "an empty object is a record with no observations",
            files: vec![("metrics.jsonl", b"{}\n".to_vec())],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("28076d7d10989d09910638a60ec1cf5c3dffd59ace86ff83fae5228946afde28"),
                vec![],
            )],
        },
        ImportCase {
            label: "text, a list and invalid UTF-8 are each one invalid line",
            files: vec![("metrics.jsonl", b"bad\n[]\n\xff\n".to_vec())],
            records: 0,
            invalid_lines: 3,
            rows: vec![
                diagnostic_row("dda4a6b4a446b8f22fc9c0f13a99d9e8b5b5daf0add4f4393b04496cbaa300f9"),
                diagnostic_row("d6a7b4b683ed7e5be2ebb5a2c35c8e6ef33b95edb1e49c4d49c45670bea1c8fc"),
                diagnostic_row("18c638a363f17d57a294c2650b9f114045a296924f8125680d023fe5f537bb9b"),
            ],
        },
        ImportCase {
            label: "an oversized line does not swallow the next line",
            files: vec![("train_metrics.jsonl", oversized_then_empty())],
            records: 1,
            invalid_lines: 1,
            rows: vec![
                diagnostic_row("e5f5b5bdd8524f7129b9ed16eedf1303cc5871b6d6b065e042ed0bf29515998b"),
                metric_row(
                    Some("28076d7d10989d09910638a60ec1cf5c3dffd59ace86ff83fae5228946afde28"),
                    vec![],
                ),
            ],
        },
        ImportCase {
            label: "an oversized unterminated tail is one invalid line",
            files: vec![("train_metrics.jsonl", vec![b'x'; 140000])],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "6a15996a646e59df06e5789c09d57776e8dee5abbd98e36b6f0071b0f92a192e",
            )],
        },
        ImportCase {
            label: "the same record in both files is journaled once",
            files: vec![
                ("metrics.jsonl", plain_line()),
                ("train_metrics.jsonl", plain_line()),
            ],
            records: 2,
            invalid_lines: 0,
            rows: vec![metric_row(None, vec![plain_observation(1)])],
        },
        ImportCase {
            label: "one byte under the line limit",
            files: vec![("metrics.jsonl", padded_line(65535))],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("1e933e4e8f270ce9e430975c8d3ba4d5bfcc90fccb96a2aede35bf134da4f654"),
                vec![small_observation(json!(1), "VALID", &[], json!(null))],
            )],
        },
        ImportCase {
            label: "exactly the line limit",
            files: vec![("metrics.jsonl", padded_line(65536))],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("1e933e4e8f270ce9e430975c8d3ba4d5bfcc90fccb96a2aede35bf134da4f654"),
                vec![small_observation(json!(1), "VALID", &[], json!(null))],
            )],
        },
        ImportCase {
            label: "one byte over the line limit",
            files: vec![("metrics.jsonl", padded_line(65537))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "7bfb3de768f6ffdc0a85cc2eee16d80d2bea7bf1a67f4a76a0737063623479b9",
            )],
        },
        ImportCase {
            label: "twice the line limit",
            files: vec![("metrics.jsonl", padded_line(131074))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "316a6577c96a2c3908fa25ac378960c54291341829a5374ae907562108025968",
            )],
        },
        ImportCase {
            label: "NaN",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"value\":NaN,\"unit\":\"u\"}\n".to_vec(),
            )],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("904d3162e090bffe484c8a01f8b583355c724899f1f8840010834f5f2a23ca75"),
                vec![failed_observation("nan")],
            )],
        },
        ImportCase {
            label: "Infinity",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"value\":Infinity,\"unit\":\"u\"}\n".to_vec(),
            )],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("665ba035990b35b8c0d6ccb2a4e5c321101094b5c5ec6f66df1226cea748079f"),
                vec![failed_observation("inf")],
            )],
        },
        ImportCase {
            label: "negative Infinity",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"value\":-Infinity,\"unit\":\"u\"}\n".to_vec(),
            )],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("545af82388b4b19587af16d306c03c2b285c0100026fb2af2aabb485ae9f23a1"),
                vec![failed_observation("-inf")],
            )],
        },
        invalid_value_case(
            "a nonfinite value inside a list",
            "[NaN]",
            "2448df15563086311dd847c300dfefee7e14e9d46e93de84128234ac7ae8ecc2",
            r#"["nan"]"#,
        ),
        ImportCase {
            label: "a nonfinite value inside the error field",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"value\":1,\"unit\":\"u\",\"error\":{\"x\":Infinity}}\n"
                    .to_vec(),
            )],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("7ff9dc27bbe4fc70de05a31432f91337f79870c6e3e8514e3765af6045ae2a3c"),
                vec![{
                    let mut observation = small_observation(json!(1), "VALID", &[], json!(null));
                    observation["error"] = json!(r#"{"x":"inf"}"#);
                    observation
                }],
            )],
        },
        invalid_value_case(
            "a list without a nonfinite number",
            r#"[1,"a",true,null]"#,
            "ea1e6fa36764040f72a0666fd98523db8fe5407a2f5b902ab93da956b1999e12",
            r#"[1,"a",true,null]"#,
        ),
        invalid_value_case(
            "an object sorts its keys and normalizes its numbers",
            r#"{"b":1,"a":2.50}"#,
            "fc484b411c0953e1192421a90cf454bcd5d69c7660cbcb3f70a79a6bf78abb0d",
            r#"{"a":2.5,"b":1}"#,
        ),
        invalid_value_case(
            "nonfinite numbers nested in a container",
            r#"{"x":[-Infinity,1e400]}"#,
            "ac39940e496f322bb371dea8e6d8a946a568e494045089a7fdf87ce375ef2ce0",
            r#"{"x":["-inf","inf"]}"#,
        ),
        invalid_value_case(
            "a boolean is not a value",
            "true",
            "e8a3ef782b0c2f496bbca4a953a925abffa0467b3c35c5a9fb6f981982f81192",
            "true",
        ),
        invalid_value_case(
            "a string is kept verbatim",
            r#""a'b\"c\n""#,
            "386b5fd5f2104f789dfcbc5bb73d1572436edf35ddab722355149e7c22550c78",
            "a'b\"c\n",
        ),
        invalid_value_case(
            "a non-ASCII string",
            r#""训练😀""#,
            "f098cca723f9361e6a022f433bd0c4963f52fb6659ae242f76a61886414ede0d",
            "训练😀",
        ),
        invalid_value_case(
            "a non-ASCII string inside a list",
            r#"["训练😀"]"#,
            "61c12f0394c707d33f3629ae43fe3b19f075ebdd2d9a15b8662ea06f470b0e33",
            r#"["训练😀"]"#,
        ),
        invalid_value_case(
            "a container's text is bounded",
            &format!("[\"{}\"]", "x".repeat(200)),
            "83e399873a1d940b4e3ad046ff881017a5203cfc96661fc7c7f886cf1e9a46be",
            &format!("[\"{}", "x".repeat(126)),
        ),
        ImportCase {
            label: "reordered invalid containers are one event",
            files: vec![(
                "metrics.jsonl",
                concat!(
                    r#"{"name":"loss","value":{"b":1,"a":[NaN]},"unit":"u"}"#,
                    "\n",
                    r#"{"unit":"u","value":{"a":[NaN],"b":1},"name":"loss"}"#,
                    "\n",
                )
                .as_bytes()
                .to_vec(),
            )],
            records: 2,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("f36da737db60fc1f2c37c5ce074da5b9da2fcb5fc8b0e59a4bcd61d679371d8d"),
                vec![failed_observation(r#"{"a":["nan"],"b":1}"#)],
            )],
        },
        ImportCase {
            label: "a literal that overflows to infinity",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"value\":1e400,\"unit\":\"u\"}\n".to_vec(),
            )],
            records: 1,
            invalid_lines: 0,
            rows: vec![metric_row(
                Some("665ba035990b35b8c0d6ccb2a4e5c321101094b5c5ec6f66df1226cea748079f"),
                vec![failed_observation("inf")],
            )],
        },
        ImportCase {
            label: "UTF-8 with a BOM and no newline is one invalid line",
            files: vec![("metrics.jsonl", encoded(Encoding::Utf8Bom))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "e93ab06972fddf6fae39549a80a3f69c44ecf07e47c6fe33ecefec99cfe597eb",
            )],
        },
        ImportCase {
            label: "UTF-16 little endian with a BOM is one invalid line",
            files: vec![("metrics.jsonl", encoded(Encoding::Utf16LeBom))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "053485b112928332cb80c805f08e9c6a376988cce3b7457dfaab631e6d398e5f",
            )],
        },
        ImportCase {
            label: "UTF-16 big endian without a BOM is one invalid line",
            files: vec![("metrics.jsonl", encoded(Encoding::Utf16Be))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "a1d6fe240d8f27e6d4456ced39b02b40a3c02419b0246df2902f9041ae627b7c",
            )],
        },
        ImportCase {
            label: "UTF-32 little endian with a BOM is one invalid line",
            files: vec![("metrics.jsonl", encoded(Encoding::Utf32LeBom))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "d1710c284fb28b9ca48f70495b15199b6e708aede5fb80969627e9197c275d5f",
            )],
        },
        ImportCase {
            label: "UTF-32 big endian without a BOM is one invalid line",
            files: vec![("metrics.jsonl", encoded(Encoding::Utf32Be))],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "513bb4651684fb93b6d65a94d1be8882c3fb6243b85186536df4c5f31f2bdac0",
            )],
        },
        ImportCase {
            label: "a BOM costs only its own line",
            files: vec![(
                "metrics.jsonl",
                [encoded(Encoding::Utf8Bom), b"\n".to_vec(), plain_line()].concat(),
            )],
            records: 1,
            invalid_lines: 1,
            rows: vec![
                diagnostic_row("31d0baf116d9b2a44b3bbf304b9fe77e3a64dbefab519bb4604a1760cc237c9f"),
                metric_row(None, vec![plain_observation(1)]),
            ],
        },
        ImportCase {
            label: "65 records cross the 64-event batch",
            files: vec![("metrics.jsonl", long_history())],
            records: 65,
            invalid_lines: 0,
            rows: (0..65)
                .map(|step| metric_row(None, vec![plain_observation(step)]))
                .collect(),
        },
        ImportCase {
            label: "a nonfinite token as a key: {NaN:1}\\n",
            files: vec![("metrics.jsonl", b"{NaN:1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "1cb1d41c6f61843fcceb47c7bf612126d69e4060ed1ecfad4a8e4a7b0a4eaef5",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {NaN : 1}\\n",
            files: vec![("metrics.jsonl", b"{NaN : 1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "d47a627de094093213b347a6738d50de50acbaf72359e996193ae62568d4faa1",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {NaN\\n: 1}\\n",
            files: vec![("metrics.jsonl", b"{NaN\n: 1}\n".to_vec())],
            records: 0,
            invalid_lines: 2,
            rows: vec![
                diagnostic_row("3ea355289919c5f19f0ea633bb687f615d9349af0d108ae6ac1c1855f90f6847"),
                diagnostic_row("8fadee21d5fa45e2e7c6e0947a12a8520351fc36e0d18ae387796ebb282c806c"),
            ],
        },
        ImportCase {
            label: "a nonfinite token as a key: {\"name\":\"loss\",\"unit\":\"u\",\"value\":{NaN: 1}}\\n",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"unit\":\"u\",\"value\":{NaN: 1}}\n".to_vec(),
            )],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "cce200c611b7848b0fe3fb256d2fff7f70cb7bf3430c14249e3b40cb98c6eec7",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {Infinity:1}\\n",
            files: vec![("metrics.jsonl", b"{Infinity:1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "135d191158cec7e091269924f782069effbc14a303d79684b380e54f34fed139",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {Infinity : 1}\\n",
            files: vec![("metrics.jsonl", b"{Infinity : 1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "da7260781dca72fc68652c48f9e823541430f6aefb6f79363bdb1ef07c3dbd6d",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {Infinity\\n: 1}\\n",
            files: vec![("metrics.jsonl", b"{Infinity\n: 1}\n".to_vec())],
            records: 0,
            invalid_lines: 2,
            rows: vec![
                diagnostic_row("f89fb5b06e02be22ba0cf01fb76995cc50b3dfd1d7623ae56d4d79a1f85fdbb2"),
                diagnostic_row("8fadee21d5fa45e2e7c6e0947a12a8520351fc36e0d18ae387796ebb282c806c"),
            ],
        },
        ImportCase {
            label: "a nonfinite token as a key: {\"name\":\"loss\",\"unit\":\"u\",\"value\":{Infinity: 1}}\\n",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"unit\":\"u\",\"value\":{Infinity: 1}}\n".to_vec(),
            )],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "8a5edf4d75e67a9a5bdb21de490c69e00e963b047520ed5368b6db2673f416d6",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {-Infinity:1}\\n",
            files: vec![("metrics.jsonl", b"{-Infinity:1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "ecef0b35f021525d159ac697fb9023174cc3a0e0ddec07d41ded115ace149397",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {-Infinity : 1}\\n",
            files: vec![("metrics.jsonl", b"{-Infinity : 1}\n".to_vec())],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "79a9f59a3ca391309bb7d1321eb096addf5d17d787fd2ce811081109e8a189aa",
            )],
        },
        ImportCase {
            label: "a nonfinite token as a key: {-Infinity\\n: 1}\\n",
            files: vec![("metrics.jsonl", b"{-Infinity\n: 1}\n".to_vec())],
            records: 0,
            invalid_lines: 2,
            rows: vec![
                diagnostic_row("9b41d07c51ce8a1aca06dcbd4f3f783ed2b28090cb85aee860c83685bc845dd1"),
                diagnostic_row("8fadee21d5fa45e2e7c6e0947a12a8520351fc36e0d18ae387796ebb282c806c"),
            ],
        },
        ImportCase {
            label: "a nonfinite token as a key: {\"name\":\"loss\",\"unit\":\"u\",\"value\":{-Infinity: 1}}\\n",
            files: vec![(
                "metrics.jsonl",
                b"{\"name\":\"loss\",\"unit\":\"u\",\"value\":{-Infinity: 1}}\n".to_vec(),
            )],
            records: 0,
            invalid_lines: 1,
            rows: vec![diagnostic_row(
                "8cf555fa82775ea16da5865185063b94eb01499e13d3309babf5eae1963f4d20",
            )],
        },
    ]
}
