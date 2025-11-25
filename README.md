# AGCMapping
## Environment
1. Install [cuda-10.2](https://developer.nvidia.com/cuda-10.2-download-archive). 
2. Create the anaconda environment.
```sh
conda create -n AGCMapping python=3.8
conda activate AGCMapping
```
3. [PyTorch](https://pytorch.org/).
```sh
pip install torch==1.9.1+cu102 torchvision==0.10.1+cu102 torchaudio==0.9.1 -f https://download.pytorch.org/whl/torch_stable.html
```

4. [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine).
```sh
conda install openblas-devel -c anaconda
git clone https://github.com/NVIDIA/MinkowskiEngine.git
cd MinkowskiEngine
export CXX=g++-7
git checkout v0.5.4 
python setup.py install --blas_include_dirs=${CONDA_PREFIX}/include --blas=openblas
cd ..
```

5. Install requirements.
```sh
pip install setuptools==58.0.4
pip install tqdm open3d tensorboard pandas matplotlib pillow ptflops timm==0.9.2
```
## How to use
```sh
1. mkdir catkin_ws && cd catkin_ws
2. mkdir src
3. git clone https://github.com/luanshuang/AGCMapping.git
4. cd .. && catkin_make
5. source devel/setup.bash
6. roslaunch ga_slam run_main.launch
7. rosrun ga_slam generate_gd_corrs.py
8. rosbag play your.bag
```

