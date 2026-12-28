#!/bin/bash
set -e

readonly BASE_URI="https://anet_accel-anet_accel_rt.s3.eu-west-2.amazonaws.com"
readonly HRT_VERSION=4.24.0
readonly REMOTE_HEF_DIR="AnetAccel8/${HRT_VERSION}/HEFS"
readonly LOCAL_EXAMPLES_HEF_DIR="../libanet_accel_rt/examples/hefs"
readonly EXAMPLES_HEFS=(
    "shortcut_net.hef"
    "shortcut_net_nv12.hef"
    "multi_network_shortcut_net.hef"
)

function create_hef_dir(){
    mkdir -p "${LOCAL_EXAMPLES_HEF_DIR}"
}

function download_hefs(){
    for hef in "${EXAMPLES_HEFS[@]}"; do
        wget -N ${BASE_URI}/${REMOTE_HEF_DIR}/${hef} -O ${LOCAL_EXAMPLES_HEF_DIR}/${hef}
    done
}

function main(){
    create_hef_dir
    download_hefs
}

main
