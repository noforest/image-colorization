import os
import sys
from datasets import load_dataset
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

def download_images(split, output_dir, nb_images):
    dataset = load_dataset("ILSVRC/imagenet-1k", split=split, streaming=True, token=HF_TOKEN)
    dataset = dataset.shuffle(seed=42, buffer_size=1000)
    
    os.makedirs(output_dir, exist_ok=True)

    for i, item in enumerate(tqdm(dataset.take(nb_images), total=nb_images, desc=split)):
        image = item["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")            
        image.save(os.path.join(output_dir, f"img_{i:05d}.jpg"), format="JPEG")

if __name__ == "__main__":
    train_dir = os.environ.get("COLORED_TRAIN", "data/imagenet/train")
    test_dir = os.environ.get("COLORED_TEST", "data/imagenet/test")

    download_images("train", train_dir, 8000)
    download_images("test", test_dir, 2000)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
