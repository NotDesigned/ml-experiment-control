# Read-only, optional part of the login-node probe. Only return aggregate counts.
set -euo pipefail
partition=$1
profile=$2
uid=$(id -u)
# Reuse this RPC, even when the site's optional QoS policy is unreadable.
settings=$(scontrol show config)
awk '
    $1=="SchedulerType" {type=$3}
    $1=="SchedulerParameters" {
        n=split($3,fields,",")
        for(i=1;i<=n;i++) if(fields[i] ~ /^bf_interval=[0-9]+$/) interval=substr(fields[i],13)
    }
    END {if(type=="sched/backfill") print "ML_EXPD_BACKFILL", (interval ? interval : "-")}
' <<< "$settings"
mode=$(awk '
    $1=="PreemptType" {type=$3}
    $1=="PreemptMode" {mode=tolower($3)}
    END {if(type!="preempt/qos" || !mode) exit 1; print mode}' <<< "$settings")
policy=$(sacctmgr -nP show qos format=Name,MaxTRESPU,Preempt,PreemptMode)
# Use allocated TRES once per job, including multi-node jobs. The per-user QoS
# limit spans partitions, so filter by partition only for the pool breakdown.
{
    printf '%s\n' "$policy"
    printf '%s\n' JOBS
    squeue -a -r -h -t RUNNING,CONFIGURING,COMPLETING,SUSPENDED,RESIZING \
        -O 'qos:130|,partition:130|,UserID:20|,tres-alloc:1024|'
} | awk -F '|' -v profile="$profile" -v partition="$partition" -v uid="$uid" -v mode="$mode" '
    function gpu(tres, fallback,   n,a,i,value) {
        n=split(tres,a,",")
        value=fallback
        for(i=1;i<=n;i++) if(a[i] ~ /^gres\/gpu=/) {
            if(a[i] !~ /^gres\/gpu=[0-9]+$/) exit 1
            value=substr(a[i],10)
        }
        return value
    }
    $0=="JOBS" {
        if(!(profile in modes)) exit 1
        jobs=1
        next
    }
    !jobs {
        if(NF!=4) exit 1
        modes[$1]=($4=="cluster" ? mode : tolower($4))
        if($1==profile) {
            limit=gpu($2,"-")
            n=split($3,targets,",")
            for(i=1;i<=n;i++) target[targets[i]]=1
        }
        next
    }
    {
        gsub(/ +/,"")
        if(NF!=5 || !($1 in modes) || $3 !~ /^[0-9]+$/ || $4 !~ /^cpu=/ || length($4)>=1024) exit 1
        g=gpu($4,0)
        if($3==uid && $1==profile) used+=g
        if($2!=partition) next
        if($1 in target && modes[$1] ~ /^(cancel|requeue)$/) preemptible+=g
        else standard+=g
    }
    END {if(jobs) print standard+0,preemptible+0,used+0,limit}
'
