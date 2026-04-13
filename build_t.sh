CANN_PATH="/home/l00918697/cann/cann-9.0.0"


function build() {
    cd ./src
    bash build.sh --pkg --soc="ascend910b" --ops=chunk_gated_delta_rule_fwd_h
    ./build_out/cann-ops-transformer-custom_linux-aarch64.run
    cd ..
}

function run_test() {
    export LD_LIBRARY_PATH=${CANN_PATH}/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
    cd ./torch_test
    bash run_gdn_fwd_h.sh
    cd ..
}

build
run_test
