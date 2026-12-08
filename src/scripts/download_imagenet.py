import os
import sys
import math, random
from datasets import load_dataset
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

def download_images(split, output_dir, nb_images, seed=42):
    dataset = load_dataset("ILSVRC/imagenet-1k", split=split, streaming=True, token=HF_TOKEN)
    os.makedirs(output_dir, exist_ok=True)

    n_shards = dataset.n_shards
    per_shard = math.ceil(nb_images / n_shards)
    shard_ids = list(range(n_shards))
    random.Random(seed).shuffle(shard_ids)

    i = 0
    with tqdm(total=nb_images, desc=split) as bar:
        for s in shard_ids:
            for item in dataset.shard(num_shards=n_shards, index=s).take(per_shard):
                image = item["image"]
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.save(os.path.join(output_dir, f"img_{i:05d}.jpg"), format="JPEG")
                i += 1
                bar.update(1)
                if i >= nb_images:
                    return

if __name__ == "__main__":
    train_dir = os.environ.get("COLORED_TRAIN", "data/imagenet/train")
    test_dir = os.environ.get("COLORED_TEST", "data/imagenet/test")

    download_images("train", train_dir, 8000)
    download_images("test", test_dir, 2000)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
