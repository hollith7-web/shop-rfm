"""의류 상품 탐색과 완료 주문 기반 고객 분석."""
from pathlib import Path

import numpy as np
import pandas as pd


class DataAnalyzer:
    def __init__(self, data_path):
        self.path = Path(data_path)

    def load_data(self):
        self.products = pd.read_csv(self.path / "products.csv")
        self.sales = pd.read_csv(self.path / "sales.csv", parse_dates=["order_date"])
        self.customers = pd.read_csv(self.path / "customers.csv", parse_dates=["signup_date"])
        with np.load(self.path / "fashion.npz") as data:
            self.images = data["images"]
            self.labels = data["labels"]
        return self.products

    def handle_missing_values(self, strategy="median", group_col="category"):
        """상품명 길이를 같은 분류의 대표값으로 대치하고 원래 결측 여부를 남긴다."""
        if strategy not in ("median", "mean"):
            raise ValueError("median 또는 mean을 선택하세요.")
        p = self.products
        if "name_missing" not in p:
            p["name_missing"] = p["name"].isna()
        length = p["name"].str.len().mask(p["name_missing"])
        by_group = length.groupby(p[group_col]).transform(strategy)
        p["name_length"] = length.fillna(by_group).fillna(length.agg(strategy))
        p[["name", "brand"]] = p[["name", "brand"]].fillna("Unknown")
        return p

    def image_features(self):
        """이미지 축은 유지하고 각 이미지의 높이와 너비만 요약한다."""
        x = self.images.astype("float32")
        horizontal = np.abs(np.diff(x, axis=2)).mean(axis=(1, 2))
        vertical = np.abs(np.diff(x, axis=1)).mean(axis=(1, 2))
        return pd.DataFrame({
            "image_id": np.arange(len(x)),
            "label": self.labels,
            "brightness": x.mean(axis=(1, 2)),
            "contrast": x.std(axis=(1, 2)),
            "edge": (horizontal + vertical) / 2,
        })

    def sample_catalog(self):
        """분류와 순번으로 실습용 표본을 만든다. 실제 SKU 사진은 아니다."""
        labels = {"Tops & Tees": 0, "Pants": 1, "Sweaters": 2,
                  "Dresses": 3, "Outerwear & Coats": 4}
        products = self.products[self.products.category.isin(labels)].sort_values("product_id")
        products["label"] = products.category.map(labels)
        images = self.image_features()
        products["position"] = products.groupby("label").cumcount()
        images["position"] = images.groupby("label").cumcount()
        return products.merge(images, on=["label", "position"], validate="one_to_one")

    def detect_outliers(self, column="retail_price", threshold=1.5):
        if threshold < 0:
            raise ValueError("IQR 배수는 0 이상이어야 합니다.")
        values = self.products[column]
        q1, q3 = values.quantile([0.25, 0.75])
        margin = (q3 - q1) * threshold
        return self.products[(values < q1 - margin) | (values > q3 + margin)]

    def summary(self):
        return self.products[["retail_price", "cost", "name_length"]].describe().T

    def calculate_rfm(self, reference_date=None):
        """완료 주문만 집계한다. 점수는 모두 3점이 가장 좋다."""
        last = self.sales.order_date.max()
        date = last if reference_date is None else pd.Timestamp(reference_date)
        if date < last:
            raise ValueError("기준일은 마지막 완료 주문일 이후 또는 당일이어야 합니다.")
        rfm = self.sales.groupby("customer_id").agg(
            last_order=("order_date", "max"),
            frequency=("order_id", "nunique"),
            monetary=("amount", "sum"),
        )
        rfm["recency"] = (date - rfm.last_order).dt.days
        rfm["monetary"] = rfm.monetary.round(2)
        rfm["R"] = np.select([rfm.recency <= 90, rfm.recency <= 365], [3, 2], 1)
        rfm["F"] = rfm.frequency.clip(upper=3)
        rfm["M"] = np.select([rfm.monetary >= 150, rfm.monetary >= 50], [3, 2], 1)

        # 먼저 맞는 조건을 적용해 고객 한 명을 한 그룹에만 배정한다.
        repeat = rfm.F >= 2
        recent = rfm.R == 3
        rfm["segment"] = np.select(
            [rfm.R == 1, recent & repeat & (rfm.M == 3), repeat, recent],
            ["Dormant", "VIP", "Loyal", "New"],
            default="One-time",
        )
        return rfm

    def cohort_retention(self, months=12):
        """완료된 최근 가입 월별로 전체 가입자 중 두 번째 이상 주문한 비율을 구한다."""
        end = self.sales.order_date.max().to_period("M") - 1
        cohorts = pd.period_range(end=end, periods=months, freq="M")
        signup = self.customers.set_index("customer_id").signup_date.dt.to_period("M")
        sizes = signup.value_counts().reindex(cohorts)

        orders = self.sales.drop_duplicates("order_id").sort_values("order_date")
        repeats = orders[orders.duplicated("customer_id")].copy()
        repeats["cohort"] = repeats.customer_id.map(signup)
        order_month = repeats.order_date.dt.to_period("M")
        repeats["age"] = order_month.astype(int) - repeats.cohort.astype(int)
        counts = repeats.groupby(["cohort", "age"]).customer_id.nunique().unstack()
        counts = counts.reindex(index=cohorts, columns=range(months)).fillna(0)
        rates = counts.div(sizes, axis=0)
        # 오른쪽 아래는 아직 관측할 수 없으므로 0으로 채우지 않는다.
        row, col = np.indices(rates.shape)
        return rates.where(row + col < months)
