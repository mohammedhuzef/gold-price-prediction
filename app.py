"""Starlette ASGI backend and launcher for the Gold Price Prediction Neo-Brutalism UI."""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import plotly
import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from market_service import (
    DEFAULT_PARITY_FACTOR,
    TROY_OUNCE_GRAMS,
    build_chart_payload,
    clear_market_cache,
    compute_daily_forecast,
    fetch_live_market_overview,
    fetch_market_data,
    get_daily_dataframe,
    load_local_market_data,
    load_model_and_metrics,
)

__all__ = [
    "api",
    "fetch_live_market_overview",
    "fetch_market_data",
    "load_local_market_data",
]

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "frontend"
PLOTLY_JS_PATH = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

model, model_metrics = load_model_and_metrics()


async def index_page(_request):
    return FileResponse(FRONTEND_DIR / "index.html")


async def plotly_bundle(_request):
    return FileResponse(
        PLOTLY_JS_PATH,
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=86400"},
    )


async def health_check(_request):
    return JSONResponse({"status": "ok"})


async def api_overview(request):
    refresh = request.query_params.get("refresh") == "1"
    if refresh:
        clear_market_cache()

    use_cache = not refresh
    live_market = fetch_live_market_overview(use_cache=use_cache)
    df_daily, using_local_fallback = get_daily_dataframe(
        use_cache=use_cache,
        fallback_usd_inr=float(live_market.get("usd_inr", 92.25)),
        parity_factor=float(live_market.get("india_parity_factor", DEFAULT_PARITY_FACTOR)),
    )
    if df_daily.empty or len(df_daily) < 8:
        return JSONResponse(
            {"error": "Market data is unavailable. Add a valid CSV file in the data folder."},
            status_code=503,
        )

    daily_forecast = compute_daily_forecast(
        model,
        df_daily,
        retail_latest_date=live_market.get("retail_latest_date"),
    )
    daily_forecast["using_local_fallback"] = using_local_fallback

    b0 = float(getattr(model, "intercept_", 1.0))
    raw_coefs = getattr(model, "coef_", [0.0, 0.0, 0.0])
    coefs = [float(raw_coefs[i]) if i < len(raw_coefs) else 0.0 for i in range(3)]

    return JSONResponse({
        "market": live_market,
        "daily_forecast": daily_forecast,
        "model_info": {
            "intercept": b0,
            "coefficients": coefs,
            "gbr_weight": float(getattr(model, "gbr_weight", 0.0)),
            "feature_names": list(getattr(model, "feature_names_in_", ["ratio_1_2", "ratio_1_3", "ratio_1_7"])),
            "metrics": model_metrics,
        },
        "constants": {
            "troy_ounce_grams": TROY_OUNCE_GRAMS,
        },
        "synced_at": datetime.datetime.now().strftime("%d %b %Y, %H:%M:%S"),
    })


async def api_chart(request):
    timeframe = request.query_params.get("timeframe", "1d")
    refresh = request.query_params.get("refresh") == "1"
    try:
        live_market = fetch_live_market_overview(use_cache=not refresh)
        payload = build_chart_payload(
            model,
            timeframe=timeframe,
            use_cache=not refresh,
            live_market=live_market,
        )
        return JSONResponse(payload)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


async def api_predict(request):
    try:
        body = await request.json()
        p1 = float(body["p1"])
        p2 = float(body["p2"])
        p3 = float(body["p3"])
        p7 = float(body["p7"])
    except (ValueError, KeyError, TypeError):
        return JSONResponse({"error": "Invalid numeric input for scenario prices."}, status_code=400)

    if p1 <= 0 or p2 <= 0 or p3 <= 0 or p7 <= 0:
        return JSONResponse({"error": "Historical scenario prices must be greater than zero."}, status_code=400)

    r12 = p1 / p2
    r13 = p1 / p3
    r17 = p1 / p7
    features = pd.DataFrame([{"ratio_1_2": r12, "ratio_1_3": r13, "ratio_1_7": r17}])
    pred_ratio = float(model.predict(features)[0])
    pred_price = p1 * pred_ratio
    diff = pred_price - p1
    pct_change = (diff / p1) * 100.0

    return JSONResponse({
        "r12": r12,
        "r13": r13,
        "r17": r17,
        "predicted_ratio": pred_ratio,
        "predicted_price": pred_price,
        "diff": diff,
        "pct_change": pct_change,
        "momentum_1d_pct": (r12 - 1.0) * 100.0,
    })


routes = [
    Route("/", endpoint=index_page),
    Route("/static/plotly.min.js", endpoint=plotly_bundle),
    Route("/api/health", endpoint=health_check),
    Route("/api/overview", endpoint=api_overview),
    Route("/api/chart", endpoint=api_chart),
    Route("/api/predict", endpoint=api_predict),
    Mount("/static", app=StaticFiles(directory=FRONTEND_DIR), name="static"),
]

api = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run(api, host="127.0.0.1", port=8501, log_level="info")
