#!/bin/bash
set -e

readonly BASE_URI="https://anet_accel-anet_accel_rt.s3.eu-west-2.amazonaws.com"
readonly HRT_VERSION=5.5.0
readonly REMOTE_HEF_DIR="AnetAccel10H/${HRT_VERSION}/HEFS"
readonly LOCAL_EXAMPLES_HEF_DIR="../libanet_accel_rt/examples/hefs"
readonly LOCAL_TUTORIALS_HEF_DIR="../libanet_accel_rt/bindings/python/platform/anet_accel_tutorials/hefs"
readonly EXAMPLES_HEFS=(
    "shortcut_net.hef"
    "shortcut_net_nv12.hef"
    "multi_network_shortcut_net.hef"
)
readonly TUTORIALS_HEFS=(
    "resnet_v1_18.hef"
    "shortcut_net.hef"
)

function create_hef_dir(){
    for d in $LOCAL_EXAMPLES_HEF_DIR $LOCAL_TUTORIALS_HEF_DIR; do
        if ! [ -d ${d} ]; then
            mkdir -p ${d}
        fi
    done
}

function download_hefs(){
    for hef in "${EXAMPLES_HEFS[@]}"; do
        wget -N ${BASE_URI}/${REMOTE_HEF_DIR}/${hef} -O ${LOCAL_EXAMPLES_HEF_DIR}/${hef}
    done
    for hef in "${TUTORIALS_HEFS[@]}"; do
        wget -N ${BASE_URI}/${REMOTE_HEF_DIR}/${hef} -O ${LOCAL_TUTORIALS_HEF_DIR}/${hef}
    done
}

function main(){
    create_hef_dir
    download_hefs
}

main
