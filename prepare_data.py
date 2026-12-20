"""공개 원본에서 분석에 필요한 열과 이미지 배열만 추린다."""
import gzip
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SHOP = "https://www.kaggle.com/api/v1/datasets/download/daichiuchigashima/thelook-ecommerce"
FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def download(url, name):
    path = DATA / name
    if not path.exists():
        print("Downloading", name, flush=True)
        temp = path.with_suffix(".part")
        urlretrieve(url, temp)
        temp.replace(path)
    return path


def prepare_tables():
    with ZipFile(download(SHOP, "look.zip")) as archive:
        def read(table, columns):
            file = "thelook_ecommerce." + table + ".csv"
            return pd.read_csv(archive.open(file), usecols=columns.split())

        products = read("products", "id category name brand department retail_price cost sku")
        users = read("users", "id created_at")
        orders = read("orders", "order_id user_id created_at status")
        items = read("order_items", "order_id product_id sale_price status")

    products.rename(columns={"id": "product_id"}, inplace=True)
    users.columns = ["customer_id", "signup_date"]
    users["signup_date"] = users["signup_date"].str[:10]
    complete = orders.loc[orders.status == "Complete", ["order_id", "user_id", "created_at"]]
    complete.columns = ["order_id", "customer_id", "order_date"]
    complete["order_date"] = complete["order_date"].str[:10]
    lines = items.loc[items.status == "Complete", ["order_id", "product_id", "sale_price"]]
    lines["amount"] = lines.pop("sale_price").round(2)
    lines = lines.merge(complete, on="order_id", validate="many_to_one")
    products.to_csv(DATA / "products.csv", index=False)
    users.to_csv(DATA / "customers.csv", index=False)
    lines.to_csv(DATA / "sales.csv", index=False)


def prepare_images():
    # IDX 파일의 헤더를 건너뛰고 픽셀과 분류 번호를 읽는다.
    image_file = "t10k-images-idx3-ubyte.gz"
    label_file = "t10k-labels-idx1-ubyte.gz"
    with gzip.open(download(FASHION + image_file, image_file)) as file:
        images = np.frombuffer(file.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(download(FASHION + label_file, label_file)) as file:
        labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)
    if len(images) != len(labels) or len(images) != 10000:
        raise ValueError("Fashion-MNIST 테스트 파일 크기를 확인하세요.")
    np.savez_compressed(DATA / "fashion.npz", images=images, labels=labels)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    prepare_tables()
    prepare_images()
    print("Ready:", DATA)
