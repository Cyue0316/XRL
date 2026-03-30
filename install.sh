conda create -n verl python==3.11
conda activate verl
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
pip install vllm==0.8.3
# pip install flash-attn --no-build-isolation
wget https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.3.12/flash_attn-2.8.0+cu124torch2.6-cp311-cp311-linux_x86_64.whl
pip install ./flash_attn-2.8.0+cu124torch2.6-cp311-cp311-linux_x86_64.whl
git clone https://github.com/volcengine/verl.git
pip install -e ".[vllm]"
conda install -c conda-forge libstdcxx-ng
pip install ipdb
pip install modelscope
pip install math-verify
pip install transformers==4.57.3
conda create --prefix /obs/conda_envs/verl --clone /home/ma-user/miniconda3/envs/verl