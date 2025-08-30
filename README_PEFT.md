# YOLO-World with PEFT

## Container

### Setup

```bash
# Docker
docker build . --tag yoloworld
# Podman
podman build . --tag yoloworld
```

- Download the model weights into the `weights` folder.
- Setup the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.17.6/install-guide.html) and generate the [Container Device Interface](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.17.6/cdi-support.html) specification.
- Run the container and open a python interpreter and run the following commands to download and cache the CLIP text model.

```bash
from transformers import CLIPTextModel, CLIPTokenizer
model_name = "openai/clip-vit-base-patch32"
tokenizer = CLIPTokenizer.from_pretrained(model_name)
text_model = CLIPTextModel.from_pretrained(model_name)
```

### Run

```bash
# Docker
docker run --rm -it --gpus all -v ./work_dirs:/yolo/work_dirs -v ./cache/huggingface:/root/.cache/huggingface  -v ./output:/yolo/output -v ./weights:/yolo/weights -v ./data:/yolo/data -v ./configs:/yolo/configs -v ./demo:/yolo/demo  -v /home/phoenixdecim/Documents/loco/LOCO_YW:/yolo/data/LOCO -v /dev/shm:/dev/shm -v ./yolo_world:/yolo/yolo_world -v ./tools:/yolo/tools -v ./third_party/mmyolo:/yolo/third_party/mmyolo -v ./ros2_wrapper:/yolo/ros2_wrapper yoloworld:latest
```

```bash
# Podman
podman run --rm -it --device nvidia.com/gpu=all -v ./work_dirs:/yolo/work_dirs -v ./cache/huggingface:/root/.cache/huggingface  -v ./output:/yolo/output -v ./weights:/yolo/weights -v ./data:/yolo/data -v ./configs:/yolo/configs -v ./demo:/yolo/demo  -v /home/phoenixdecim/Documents/loco/LOCO_YW:/yolo/data/LOCO -v /dev/shm:/dev/shm -v ./yolo_world:/yolo/yolo_world -v ./tools:/yolo/tools ./third_party/mmyolo:/yolo/third_party/mmyolo -v ./ros2_wrapper:/yolo/ros2_wrapper yoloworld:latest
```

## Finetuning on LOCO dataset
- Download the [LOCO](https://github.com/tum-fml/loco) dataset.
- Utility scripts for the LOCO dataset are in `utils/loco-utils`.
- Prepare the dataset using the `convert_loco_stratified.py` script in `loco-utils`.
- Adjust the configuration scripts in `configs/custom` as required.
- Run the following command to start the training process.

```bash
./tools/dist_train.sh configs/custom/<config_file> <no_of_gpus> --amp
```

### Reparametrization

```bash
# Generate text embeddings
python3 tools/generate_text_prompts.py --text data/texts/loco_class_texts.json --out work_dirs/loco_text_embeddings.npy --model "openai/clip-vit-base-patch32"
```

```bash
# Create reparametrized model
python3 tools/reparameterize_yoloworld.py \
    --model weights/l_stage1-7d280586.pth \
    --out-dir work_dirs/reparametrized_modules/ \
    --text-embed work_dirs/loco_text_embeddings.npy \
    --conv-neck
```

## Inference

```bash
# Inference on images
PYTHONPATH=./ python3 demo/test.py configs/custom/<config_file> <weights> <test_dir> <prompts_comma_sep> --annotation --output-dir <output_dir> --threshold <threshold> --reparam <bool>
```

```bash
# Inference on video
PYTHONPATH=./ python3 demo/video_demo.py configs/custom/<config_file> <weights> <video_file> <prompts_comma_sep> --score-thr <threshold> --out <output_file> --reparam <bool>
```
