import argparse
import json
import logging
import os
from datetime import date, datetime
from typing import Optional, List, Type, Any, Dict

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, EmailStr, field_validator
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from fastapi import FastAPI, HTTPException

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DB_URL = os.getenv("DB_URL")
if not DB_URL:
    raise RuntimeError("DB_URL is not set in environment")
RAW_DIR = os.getenv("RAW_DIR", "./raw")
engine = create_engine(DB_URL, future=True)

class CustomerRow(BaseModel):
    external_id: str
    full_name: str
    email: Optional[EmailStr] = None
    phone: Optional[str] = None

    @field_validator("full_name")
    def name_not_blank(cls, v):
        if v is None or str(v).strip() == "":
            raise ValueError("full_name is required")
        return str(v).strip()

class OrderRow(BaseModel):
    order_no: str
    customer_external_id: str
    amount: float
    currency: str = "USD"
    order_date: date

    @field_validator("amount")
    def non_negative_amount(cls, v):
        if v is None:
            raise ValueError("amount is required")
        try:
            fv = float(v)
        except Exception:
            raise ValueError("amount must be numeric")
        if fv < 0:
            raise ValueError("amount must be >= 0")
        return fv


def read_customers(path: str) -> pd.DataFrame:
    logger.info(f"Reading customers from {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Customers file not found: {path}")
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename = {"id": "external_id", "name": "full_name"}
    df = df.rename(columns=rename)
    expected = ["external_id", "full_name"]
    for col in expected:
        if col not in df.columns:
            raise ValueError(f"Missing required column in customers file: {col}")
    cols = [c for c in ["external_id", "full_name", "email", "phone"] if c in df.columns]
    result = df[cols].copy()
    result = result.reset_index(drop=True)
    return result


def read_orders(path: str) -> pd.DataFrame:
    logger.info(f"Reading orders from {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Orders file not found: {path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    needed = ["order_no", "customer_external_id", "amount", "currency", "order_date"]
    for n in needed:
        if n not in df.columns:
            raise ValueError(f"Missing column: {n}")
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce").dt.date
    if df["order_date"].isna().any():
        raise ValueError("Some order_date values could not be parsed")
    result = df[needed].copy()
    result = result.reset_index(drop=True)
    return result


def validate_df(df: pd.DataFrame, model_class: Type[BaseModel]) -> pd.DataFrame:
    errors: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        row_dict = {k: (None if (pd.isna(v) or v == "") else v) for k, v in row.to_dict().items()}
        try:
            obj = model_class(**row_dict)
            valid_rows.append(obj.model_dump())
        except Exception as e:
            errors.append({"index": int(i), "error": str(e), "row": row_dict})
    if errors:
        os.makedirs("./logs", exist_ok=True)
        err_path = os.path.join("./logs", f"validation_errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2, default=str)
        logger.warning(f"Validation produced {len(errors)} errors. Saved to {err_path}")
    return pd.DataFrame(valid_rows)


def clean_dedup_customers(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    if "external_id" in df.columns:
        df = df.drop_duplicates(subset=["external_id"]).copy()
    df = df.reset_index(drop=True)
    if "full_name" in df.columns:
        df["full_name"] = df["full_name"].astype(str).str.strip()
    if "email" in df.columns:
        df.loc[:, "email"] = df["email"].where(pd.notnull(df["email"]), None)
        df.loc[:, "email"] = df["email"].apply(lambda x: x.lower().strip() if isinstance(x, str) and x.strip() != "" else None)
    logger.info(f"Customers deduped: {before} -> {len(df)}")
    return df


def clean_dedup_orders(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    if "order_no" in df.columns:
        df = df.drop_duplicates(subset=["order_no"]).copy()
    df = df.reset_index(drop=True)
    logger.info(f"Orders deduped: {before} -> {len(df)}")
    return df


def upsert_dataframe(df: pd.DataFrame, table: str, conflict_cols: List[str]):
    if df.empty:
        logger.info(f"Nothing to upsert into {table}")
        return
    df = df.where(pd.notnull(df), None)
    cols = list(df.columns)
    insert_cols = ", ".join(cols)
    placeholders = ", ".join([f":{c}" for c in cols])
    update_cols = [c for c in cols if c not in conflict_cols]
    set_clause = ", ".join([f"{c}=EXCLUDED.{c}" for c in update_cols]) if update_cols else ""
    conflict_clause = ", ".join(conflict_cols)
    if set_clause:
        sql = f"INSERT INTO {table} ({insert_cols}) VALUES ({placeholders}) ON CONFLICT ({conflict_clause}) DO UPDATE SET {set_clause}"
    else:
        sql = f"INSERT INTO {table} ({insert_cols}) VALUES ({placeholders}) ON CONFLICT ({conflict_clause}) DO NOTHING"
    records = df.to_dict(orient="records")
    try:
        with engine.begin() as conn:
            conn.execute(text(sql), records)
        logger.info(f"Upserted {len(records)} rows into {table}")
    except SQLAlchemyError as e:
        logger.exception(f"Failed to upsert into {table}: {e}")
        raise


def cmd_ingest(customers_path: Optional[str], orders_path: Optional[str]):
    if customers_path:
        customers = read_customers(customers_path)
        customers = validate_df(customers, CustomerRow)
        customers = clean_dedup_customers(customers)
        upsert_dataframe(customers, "customers", ["external_id"])
    if orders_path:
        orders = read_orders(orders_path)
        orders = validate_df(orders, OrderRow)
        orders = clean_dedup_orders(orders)
        upsert_dataframe(orders, "orders", ["order_no"])


def cmd_backfill(date_from: str, date_to: str):
    orders_path = os.path.join(RAW_DIR, "orders_backfill.csv")
    if not os.path.exists(orders_path):
        logger.warning("No backfill file found at %s — skipping", orders_path)
        return
    orders = read_orders(orders_path)
    mask = (orders["order_date"] >= pd.to_datetime(date_from).date()) & (orders["order_date"] <= pd.to_datetime(date_to).date())
    orders = orders.loc[mask]
    orders = validate_df(orders, OrderRow)
    orders = clean_dedup_orders(orders)
    upsert_dataframe(orders, "orders", ["order_no"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="data modernization etl")
    sub = parser.add_subparsers(dest="cmd")

    p1 = sub.add_parser("ingest", help="ingest customers/orders from files")
    p1.add_argument("--customers", type=str, required=False)
    p1.add_argument("--orders", type=str, required=False)

    p2 = sub.add_parser("backfill", help="backfill orders by date range")
    p2.add_argument("--from", dest="date_from", required=True)
    p2.add_argument("--to", dest="date_to", required=True)

    args = parser.parse_args()
    if args.cmd == "ingest":
        cmd_ingest(args.customers, args.orders)
    elif args.cmd == "backfill":
        cmd_backfill(args.date_from, args.date_to)
    else:
        parser.print_help()


app = FastAPI(title="company data api", version="1.0")

class CustomerIn(BaseModel):
    external_id: str
    full_name: str
    email: EmailStr | None = None
    phone: str | None = None

class OrderIn(BaseModel):
    order_no: str
    customer_external_id: str
    amount: float
    currency: str = "USD"
    order_date: date


@app.post("/customers")
def create_or_update_customer(payload: CustomerIn):
    sql = text(
        """
        INSERT INTO customers(external_id, full_name, email, phone)
        VALUES(:external_id, :full_name, :email, :phone)
        ON CONFLICT (external_id) DO UPDATE SET
            full_name=EXCLUDED.full_name,
            email=EXCLUDED.email,
            phone=EXCLUDED.phone
        RETURNING id;
        """
    )
    try:
        with engine.begin() as conn:
            res = conn.execute(sql, payload.model_dump())
            new_id = res.scalar()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"id": new_id, "status": "upserted"}


@app.post("/orders")
def create_or_update_order(payload: OrderIn):
    sql = text(
        """
        INSERT INTO orders(order_no, customer_external_id, amount, currency, order_date)
        VALUES(:order_no, :customer_external_id, :amount, :currency, :order_date)
        ON CONFLICT (order_no) DO UPDATE SET
            customer_external_id=EXCLUDED.customer_external_id,
            amount=EXCLUDED.amount,
            currency=EXCLUDED.currency,
            order_date=EXCLUDED.order_date
        RETURNING id;
        """
    )
    try:
        with engine.begin() as conn:
            res = conn.execute(sql, payload.model_dump())
            new_id = res.scalar()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"id": new_id, "status": "upserted"}


@app.get("/metrics/revenue-by-day")
def revenue_by_day():
    sql = text(
        """
        SELECT order_date, SUM(amount) AS revenue
        FROM orders
        GROUP BY order_date
        ORDER BY order_date
        """
    )
    with engine.begin() as conn:
        rows = conn.execute(sql).mappings().all()
    return list(rows)
