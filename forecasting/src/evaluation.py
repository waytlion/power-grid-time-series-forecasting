import logging
import time
import numpy as np
import os
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

LOGGER = logging.getLogger(__name__)

def _infer_single_bus(b, starts, full_data, win, hor, sarima, sigma, mu):
    """SARIMA inference for one bus over all test hours. Model is rebuilt from the stored params,
    extended for up to 240 steps, then reset to the last `win` hours."""
    bus_preds = []

    if len(starts) == 0:
        return b, np.array(bus_preds)

    params = sarima.bus_params.get(b)
    if params is None:
        for _ in starts:
            bus_preds.append(np.full(hor, np.nan))
        return b, np.array(bus_preds)

    def _build_result(history):
        model = SARIMAX(
            history,
            order=sarima.order,
            seasonal_order=sarima.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.filter(params)

    try:
        t0 = starts[0]
        hist_scaled = full_data[t0 - win : t0, b, 0]
        current_res = _build_result(hist_scaled)
        fc = current_res.forecast(steps=hor)
        bus_preds.append(fc * sigma + mu)
        
        extend_count = 0

        for i in range(1, len(starts)):
            t_curr = starts[i]

            is_contiguous = (t_curr - starts[i-1]) == 1
            if is_contiguous and extend_count < 240:
                new_data = full_data[starts[i - 1] : t_curr, b, 0]
                current_res = current_res.extend(new_data)
                extend_count += 1
            else:
                # reset on a fixed window (constant time + memory)
                hist_scaled = full_data[t_curr - win : t_curr, b, 0]
                current_res = _build_result(hist_scaled)
                extend_count = 0
            
            fc = current_res.forecast(steps=hor)
            bus_preds.append(fc * sigma + mu)

    except Exception as e:
        # failed: NaN for the rest
        while len(bus_preds) < len(starts):
            bus_preds.append(np.full(hor, np.nan))

    return b, np.array(bus_preds)  # (len(starts), horizon)

class RollingDataset(Dataset):
    def __init__(self, data, split_indices, input_window, forecast_horizon):
        """Rolling windows over data [T, N, F]: x = [t-W, t), y = [t, t+H)."""
        self.data = data
        self.input_window = input_window
        self.forecast_horizon = forecast_horizon
        
        valid_mask = np.zeros(self.data.shape[0], dtype=bool)
        valid_mask[split_indices] = True
        valid_mask[:input_window] = False
        if forecast_horizon > 0: 
            valid_mask[-forecast_horizon:] = False
        self.valid_starts = np.where(valid_mask)[0]

    def __len__(self):
        return len(self.valid_starts)

    def __getitem__(self, idx):
        t = self.valid_starts[idx]
        x = self.data[t - self.input_window : t]
        y = self.data[t : t + self.forecast_horizon]
        
        return torch.from_numpy(x), torch.from_numpy(y)

def prepare_xgb_data(full_data_scaled, indices, input_window, forecast_horizon, step_size, n_state=0):
    """
    Flatten windows for XGBoost. Features: Pd lags, lags of n_state extra channels, time features, bus id.
    Y: Pd for the next forecast_horizon steps.
    """
    T, N_buses, F = full_data_scaled.shape
    n_lag_ch = 1 + n_state
    n_time_feats = F - n_lag_ch
    valid_indices = [t for t in indices if t >= input_window and t <= T - forecast_horizon]
    sampled_indices = valid_indices[::step_size]  # downsampling for RAM

    n_samples = len(sampled_indices) * N_buses
    n_features = input_window * n_lag_ch + n_time_feats + 1
    LOGGER.info("Allocating RAM for %s samples", n_samples)

    X = np.empty((n_samples, n_features), dtype=np.float32)
    Y = np.empty((n_samples, forecast_horizon), dtype=np.float32)
    lag_len = input_window * n_lag_ch
    row_idx = 0
    for t in tqdm(sampled_indices, desc="Building XGB Dataset"):
        time_feats = full_data_scaled[t, 0, n_lag_ch:]

        for bus in range(N_buses):
            for c in range(n_lag_ch):
                X[row_idx, c*input_window:(c+1)*input_window] = full_data_scaled[t-input_window:t, bus, c]

            X[row_idx, lag_len : lag_len+n_time_feats] = time_feats
            X[row_idx, lag_len+n_time_feats] = bus

            Y[row_idx, :] = full_data_scaled[t : t+forecast_horizon, bus, 0]

            row_idx += 1

    return X, Y



def get_scaling_factors(full_data, train_idx, scaler, m=24):
    """In-sample seasonal naive error (lag m) on train, scale for MASE / MSSE."""
    train_load_scaled = full_data[train_idx, :, 0]
    sigma, mu = np.sqrt(scaler.var_[0]), scaler.mean_[0]
    train_mw = train_load_scaled * sigma + mu
    
    y_true = train_mw[m:].flatten()
    y_naive = train_mw[:-m].flatten()
    
    denom_mae = np.mean(np.abs(y_true - y_naive))
    denom_mse = np.mean((y_true - y_naive)**2)
    
    return denom_mae, denom_mse

def run_evaluation(full_data, test_idx, xgb, tgt, sarima, mask, scaler, cfg, device='cpu'):
    results = {"true": [], "xgb": [], "snaive": []}
    infer_times = {"xgb": 0.0, "snaive": 0.0, "tgt": 0.0, "sarima": 0.0}
    if tgt is not None:
        results["tgt"] = []
    if sarima is not None:
        results["sarima"] = []
    
    T, N, F = full_data.shape
    win, hor = cfg["INPUT_WINDOW"], cfg["FORECAST_HORIZON"]
    n_lag_ch = 1 + cfg.get("n_state", 0)
    n_time_feats = F - n_lag_ch
    
    # EVAL_HOUR: None = all test times, int = only that hour
    if cfg["EVAL_HOUR"] is None:
        starts = [t for t in test_idx if t >= win and t <= T - hor]
    else:
        starts = [t for t in test_idx if t % 24 == cfg["EVAL_HOUR"] and t >= win and t <= T - hor]
    
    if tgt is not None:
        tgt.eval()
    sigma, mu = np.sqrt(scaler.var_[0]), scaler.mean_[0]
    
    LOGGER.info("Evaluating %s days", len(starts))

    # threads, fitted SARIMA objects don't pickle well
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    if n_jobs < 1:
        n_jobs = 1
    n_jobs = min(n_jobs, N)

    sarima_all_preds = None
    if sarima is not None:
        # SARIMA (parallel over buses)
        LOGGER.info("Parallelizing SARIMA inference across %s buses with %s threads", N, n_jobs)
        t0_sarima = time.time()
        sarima_results = Parallel(n_jobs=n_jobs, backend="threading", prefer="threads", verbose=10)(
            delayed(_infer_single_bus)(
                b, starts, full_data, win, hor, sarima, sigma, mu
            ) for b in range(N)
        )
        infer_times["sarima"] += time.time() - t0_sarima

        sarima_all_preds = np.zeros((len(starts), N, hor))
        for b, preds in sarima_results:
            sarima_all_preds[:, b, :] = preds

    # XGB / TGT
    LOGGER.info("Running XGBoost and PyTorch inference")
    for idx, t in enumerate(tqdm(starts)):
        xgb_in = []
        for b in range(N):
            lag_block = np.concatenate([full_data[t-win:t, b, c] for c in range(n_lag_ch)])
            xgb_in.append(np.concatenate([
                lag_block,
                full_data[t, b, n_lag_ch:n_lag_ch+n_time_feats],
                [b]
            ]))
        X_xgb = np.array(xgb_in)
        
        X_tgt = torch.from_numpy(full_data[t-win:t]).unsqueeze(0).float().to(device)

        t0_xgb = time.time()
        # keep 2-D, XGB returns 1-D at hor=1
        pred_xgb = xgb.predict(X_xgb).reshape(-1, hor)
        infer_times["xgb"] += time.time() - t0_xgb
        
        lag = cfg["SNAIVE_LAG"]
        t0_snaive = time.time()
        pred_naive = full_data[t-lag : t-lag+hor, :, 0].T
        infer_times["snaive"] += time.time() - t0_snaive
        
        if sarima is not None:
            pred_sarima = sarima_all_preds[idx]
        
        if tgt is not None:
            t0_tgt = time.time()
            with torch.no_grad():
                pred_tgt = tgt(X_tgt, mask).cpu().numpy().squeeze(0).T
            infer_times["tgt"] += time.time() - t0_tgt
        else:
            pred_tgt = None

        # unscale
        s = cfg.get("TARGET_DAY_START_IDX", 0)
        e = hor
        if s >= e:
            s = 0
        Y_true = full_data[t:t+hor, :, 0].T
        
        results["xgb"].append((pred_xgb[:, s:e] * sigma) + mu)
        results["snaive"].append((pred_naive[:, s:e] * sigma) + mu)
        if sarima is not None:
            results["sarima"].append(pred_sarima[:, s:e])
        results["true"].append((Y_true[:, s:e] * sigma) + mu)
        if tgt is not None:
            results["tgt"].append((pred_tgt[:, s:e] * sigma) + mu)

    final_results = {k: np.array(v) for k, v in results.items()}
    
    # failed SARIMA -> SNaive
    if "sarima" in final_results:
        sarima_nans = np.isnan(final_results["sarima"])
        num_failures = np.sum(sarima_nans)
        if num_failures > 0:
            LOGGER.warning("SARIMA inference failed on %s timesteps. Applying SNAIVE fallback.", num_failures)
            final_results["sarima"][sarima_nans] = final_results["snaive"][sarima_nans]

    return final_results, starts, infer_times

def print_metrics(res, scale_mae, scale_mse):
    """RMSE, MAE, MAPE, MASE, MSSE"""
    truth = res["true"].flatten()

    LOGGER.info("=== FINAL BENCHMARK RESULTS ===")
    header = f"{'Model':<10} | {'RMSE [MW]':<10} | {'MAE [MW]':<10} | {'MAPE [%]':<10} | {'MASE':<10} | {'MSSE':<10}"
    LOGGER.info(header)
    LOGGER.info("%s", "-" * len(header))
    
    metrics_store = {}
    
    for model_name in ["snaive", "xgb", "sarima", "tgt"]:
        if model_name not in res:
            continue
        if len(res[model_name]) == 0:
            continue
        pred = res[model_name].flatten()
        
        rmse = np.sqrt(mean_squared_error(truth, pred))
        mae = mean_absolute_error(truth, pred)
        mask = np.abs(truth) > 0.05  # MAPE only where truth != 0
        if mask.sum() > 0: 
            mape = np.mean(np.abs((truth[mask] - pred[mask]) / truth[mask])) * 100.0
        else:
            mape = float('nan')
        
        # scaled by the naive training error
        mase = mae / scale_mae
        msse = (rmse**2) / scale_mse
        
        metrics_store[model_name] = rmse
        
        name_display = "TinyTGT" if model_name == "tgt" else model_name.upper()
        LOGGER.info(
            "%s",
            f"{name_display:<10} | {rmse:.4f}     | {mae:.4f}     | {mape:.2f}%     | {mase:.4f}     | {msse:.4f}",
        )

    LOGGER.info("%s", "-" * len(header))
