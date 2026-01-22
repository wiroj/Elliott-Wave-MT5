import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import os
import sys
import argparse
import json
from datetime import datetime
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Handle ONNX libraries
ONNX_EXPORT_AVAILABLE = False
ONNX_INFERENCE_AVAILABLE = False

try:
    from skl2onnx import to_onnx
    import onnxmltools
    from onnxmltools.convert import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    ONNX_EXPORT_AVAILABLE = True
except ImportError as e:
    print(f"Warning: skl2onnx/onnxmltools not found ({e}). ONNX Export disabled.")

try:
    import onnxruntime as ort
    ONNX_INFERENCE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: onnxruntime not found ({e}). Using native XGBoost for inference.")
except Exception as e:
    print(f"Warning: onnxruntime init error ({e}). Using native XGBoost for inference.")



# ==========================================
# Phase 0: Configuration
# ==========================================
class Config:
    TARGET_SYMBOL = "XAUUSD"
    
    # Timeframes
    TIMEFRAME_MN1 = mt5.TIMEFRAME_MN1
    TIMEFRAME_W1 = mt5.TIMEFRAME_W1
    TIMEFRAME_D1 = mt5.TIMEFRAME_D1
    
    # Data counts
    COUNT_MN1 = 2000
    COUNT_W1 = 5000
    COUNT_D1 = 5000
    
    @staticmethod
    def get_paths(symbol):
        return {
            'csv_w1': f"{symbol}_W1_training_data.csv",
            'csv_d1': f"{symbol}_D1_training_data.csv",
            'model_w1_onnx': f"{symbol}_w1.onnx",
            'model_d1_onnx': f"{symbol}_d1.onnx",
            'model_w1_json': f"{symbol}_w1.json",
            'model_d1_json': f"{symbol}_d1.json"
        }

# ==========================================
# Phase 1: Data Acquisition & Indicators
# ==========================================
class DataLoader:
    def __init__(self, symbol, mock_mode=False):
        self.symbol = symbol
        self.mock_mode = mock_mode
        self.paths = Config.get_paths(symbol)
        
    def connect_mt5(self):
        if self.mock_mode:
            return True
        if not mt5.initialize():
            print(f"initialize() failed, error code = {mt5.last_error()}")
            return False
        return True

    def fetch_data(self, timeframe, count):
        if self.mock_mode:
            # In mock mode, we try to load from existing CSV or JSON if available, 
            # primarily to test the LOGIC, not the data fetching.
            # For simplicity in this script, Mock Mode might just return random data or specific test set.
            # But let's try to load the local 'json' files if they exist as 'historical data'
            
            # Map timeframe to file
            tf_name = "w1" if timeframe == Config.TIMEFRAME_W1 else "d1" if timeframe == Config.TIMEFRAME_D1 else "mn1"
            json_path = f"{self.symbol}_{tf_name}.json" # Assuming standard naming from previous runs or Universal
            
            # If standard JSON model files exist, they contain model not data. 
            # We need raw data. Let's look for CSV.
            csv_path = self.paths['csv_w1'] if timeframe == Config.TIMEFRAME_W1 else self.paths['csv_d1']
            
            if os.path.exists(csv_path):
                print(f"[Mock] Loading data from {csv_path}")
                df = pd.read_csv(csv_path)
                return df
                
            print(f"[Mock] No data found for {tf_name}, generating random data for testing flow.")
            # Generate dummy data
            dates = pd.date_range(end=datetime.now(), periods=200)
            df = pd.DataFrame({'time': dates, 'open': 2000, 'high': 2010, 'low': 1990, 'close': 2005, 'tick_volume': 100})
            df['close'] = df['close'] + np.random.randn(200).cumsum() # Random walk
            return df

        # Real Mode
        if not self.connect_mt5():
             return None

        # Check symbol visibility
        if not mt5.symbol_select(self.symbol, True):
            print(f"Failed to select {self.symbol}")
            return None

        rates = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, count)
        if rates is None:
            print(f"Failed to copy rates for {self.symbol} (Error: {mt5.last_error()})")
            return None
            
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df

    def calculate_indicators(self, df):
        if df is None or df.empty:
            return None
        
        # Ensure numeric
        cols = ['open', 'high', 'low', 'close']
        for c in cols:
            df[c] = pd.to_numeric(df[c])

        close = df['close']
        
        # --- EMA ---
        df['EMA10'] = close.ewm(span=10, adjust=False).mean()
        df['EMA25'] = close.ewm(span=25, adjust=False).mean()
        
        # --- MACD (12, 26, 9) ---
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df['MACD_Main'] = ema12 - ema26
        df['MACD_Signal'] = df['MACD_Main'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD_Main'] - df['MACD_Signal']
        
        # --- RSI (14) ---
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        alpha = 1.0 / 14.0
        avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # --- [NEW] Features: Slope & Distance ---
        # Distance %
        df['Pct_Dist_EMA10'] = (close - df['EMA10']) / df['EMA10'] * 100
        df['Pct_Dist_EMA25'] = (close - df['EMA25']) / df['EMA25'] * 100
        
        # Slope (Rate of Change of EMA) - Lookback 1 bar
        df['Slope_EMA10'] = df['EMA10'].diff()
        df['Slope_EMA25'] = df['EMA25'].diff()
        
        # Clean up
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        return df

# ==========================================
# Phase 2: Monthly Logic (Rule-based)
# ==========================================
class MonthlyClassifier:
    @staticmethod
    def classify(row):
        # Specific Rules for Phase 2
        p = row['close']
        e10 = row['EMA10']
        e25 = row['EMA25']
        macd = row['MACD_Main']
        hist = row['MACD_Hist'] # Use hist to detect 'Mountains' vs 'Correction'
        rsi = row['RSI']
        
        # Wave 3: Super Bullish
        # Price > EMA10 > EMA25 AND MACD > 0 (Mountain) AND RSI > 60
        if p > e10 and e10 > e25 and macd > 0 and rsi > 60:
            return "Wave 3 (Super Bullish)"
            
        # Wave 4/2: Correction in Uptrend
        # Price dips to EMA10/25 but > EMA25 AND MACD > 0 AND RSI > 40
        # "Price touches EMA10/25" -> implied by 'p' relative to e10/e25 or recent history.
        # Simplified: p < e10 but > e25 OR (p > e10 but recently dipped - hard to tell in 1 row)
        # Let's say: Price is supported by EMA25.
        elif p > e25 and macd > 0 and rsi > 40 and (p <= e10 * 1.01): # Near or under EMA10
             return "Wave 4/2 (Correction)"
             
        # Wave 5: Ending
        # Price New High (Hard to tell without history) but Divergence.
        # Logic: Price > EMA10 but MACD or RSI is relatively weak?
        # Simplified row logic: Price is high, but MACD hist is declining?
        elif p > e10 and macd > 0 and hist < 0: # Histogram falling while price high
             return "Wave 5 (Ending)"
        
        # Wave A/C: Bearish
        # Price < EMA25 AND MACD < 0
        elif p < e25 and macd < 0:
             return "Wave A/C (Bearish)"
             
        # Reversal (Wave 1):
        # Price CrossOver EMA25 Up (Recently > EMA25) AND MACD > Signal (Hist > 0)
        # Assuming we just crossed recently
        elif p > e25 and macd > row['MACD_Signal'] and macd < 0: # Golden Cross below zero or just emergent
             return "Wave 1 (Reversal)"
             
        return "Indeterminate/Sideways"

# ==========================================
# Phase 3: AI Training Logic (Labeling)
# ==========================================
class LabelGenerator:
    @staticmethod
    def create_wave_labels(df):
        # Look-ahead / Contextual Labeling for W1/D1
        labels = []
        
        # Pre-calc for performance
        price = df['close']
        low = df['low']
        high = df['high']
        ema10 = df['EMA10']
        ema25 = df['EMA25']
        macd = df['MACD_Main']
        hist = df['MACD_Hist']
        rsi = df['RSI']
        
        # We need a window to determine peaks/troughs for divergence logic or 'New High'
        
        for i in range(len(df)):
            label = "Unknown"
            
            # Current values
            p = price.iloc[i]
            e10 = ema10.iloc[i]
            e25 = ema25.iloc[i]
            m = macd.iloc[i]
            h = hist.iloc[i]
            r = rsi.iloc[i]
            
            # Context
            prev_p = price.iloc[i-1] if i > 0 else p
            prev_m = macd.iloc[i-1] if i > 0 else m
            prev_h = hist.iloc[i-1] if i > 0 else h
            
            # Rising/Falling
            m_rising = m > prev_m
            h_rising = h > prev_h
            
            # 1. Wave 1 (The Turn): Breakout EMA25 + MACD Golden Cross (Below 0)
            # Logic: Price > EMA25 AND (MACD < 0 but Signal Cross Up OR MACD just crossed 0)
            if p > e25 and m < 0 and h > 0:
                label = "1"
            
            # 3. Wave 3 (The Run): Price > EMA10 AND MACD > 0 & Rising AND RSI 50-70++
            elif p > e10 and m > 0 and h_rising and r >= 50:
                label = "3"
                
            # 4. Wave 4 (Profit Taking): MACD > 0 but Hist Falling, RSI 50-40
            elif m > 0 and not h_rising and (40 <= r <= 60):
                label = "4"
                
            # 5. Wave 5 (Divergence): Price > EMA10 (usually) but Hist weak/diverging
            # Hard to detect divergence on single row without peak memory.
            # Simplified: Price > EMA10, MACD > 0, Hist < 0 (Falling momentum while price high) -> Similar to logic in Monthly
            elif p > e10 and m > 0 and h < 0:
                 label = "5"
            
            # A. Wave A (The Crash): Break EMA25 First Time + MACD Cut Down
            # Logic: Price < EMA25 (just broken?) OR Price < EMA10 and MACD falling fast
            elif p < e25 and m_rising == False:
                 label = "A"
                 
            # B. Wave B (Bull Trap): Bounce (RSI < 60), MACD < 0 or near 0
            elif p > e10 and m <= 0 and r < 60:
                 label = "B"
                 
            # C. Wave C (Downfall): Deep drop
            elif p < e10 and m < 0 and r < 40:
                 label = "C"
                 
            # 2. Wave 2 (Retest): RSI < 50, but Price > Start? 
            # Often Price is between EMA10 and EMA25 or testing EMA25 support.
            elif e25 < p < e10 and m > 0 and r < 50:
                 label = "2"
            
            labels.append(label)
            
        df['Label'] = labels
        # Forward fill 'Unknown' with previous label to stabilize or ignore?
        # For training, better to drop Unknowns or keep strictly matched ones.
        return df

# ==========================================
# Phase 4: XGBoost Training
# ==========================================
class ModelTrainer:
    def __init__(self, symbol):
        self.symbol = symbol
        self.paths = Config.get_paths(symbol)
        
    def prepare_features(self, df):
        # Features from request + New ones
        # Input features: RSI, MACD, MACD_Hist, %Dist EMA10, %Dist EMA25, Slope EMA
        features = [
            'RSI', 'MACD_Main', 'MACD_Hist', 
            'Pct_Dist_EMA10', 'Pct_Dist_EMA25',
            'Slope_EMA10', 'Slope_EMA25' # Added Slope EMA25 for symmetry
        ]
        
        df = df.dropna()
        # Filter Unknown
        df = df[df['Label'] != "Unknown"]
        
        X = df[features]
        y = df['Label']
        return X, y

    def train(self, df, timeframe_name):
        print(f"\nTraining Model for {timeframe_name}...")
        
        X, y = self.prepare_features(df)
        if len(y) < 50:
            print("Not enough labeled data to train.")
            return

        # 1. Filter classes with too few samples (<2) to allow stratified split
        class_counts = y.value_counts()
        valid_classes = class_counts[class_counts >= 2].index
        
        # We need to filter X and y together. 
        # X is a DataFrame, y is Series. Indices should match.
        mask = y.isin(valid_classes)
        X = X[mask]
        y = y[mask]
        
        if len(y) < 50 or len(valid_classes) < 2:
            print("Not enough valid labeled data to train (need >1 classes with >1 samples).")
            return

        # Encode Labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Save Label Mapping (Classes)
        print(f"Classes: {le.classes_}")
        
        # Split (Stratified to ensure all classes in train/test)
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
        
        # Train
        # Use simple numeric features (numpy) to avoid ONNX feature name mismatch
        X_train_np = X_train.to_numpy()
        X_test_np = X_test.to_numpy()
        
        model = XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, 
            eval_metric='mlogloss',
            objective='multi:softprob', 
            num_class=len(le.classes_)
        )
        model.fit(X_train_np, y_train)
        
        print(f"Score: {model.score(X_test_np, y_test):.4f}")
        
        # Export JSON
        json_path = self.paths['model_w1_json'] if timeframe_name == "W1" else self.paths['model_d1_json']
        model.save_model(json_path)
        print(f"Saved JSON: {json_path}")
        
        # Export ONNX
        if ONNX_EXPORT_AVAILABLE:
            onnx_path = self.paths['model_w1_onnx'] if timeframe_name == "W1" else self.paths['model_d1_onnx']
            try:
                # XGBoost via sklearn interface + onnxmltools
                # We need to ensure input types match.
                initial_type = [('float_input', FloatTensorType([None, X.shape[1]]))]
                onx = convert_xgboost(model, initial_types=initial_type)
                with open(onnx_path, "wb") as f:
                    f.write(onx.SerializeToString())
                print(f"Saved ONNX: {onnx_path}")
            except Exception as e:
                print(f"ONNX Export Error: {e}")
                
        # Save CSV Debug
        csv_path = self.paths['csv_w1'] if timeframe_name == "W1" else self.paths['csv_d1']
        df.to_csv(csv_path, index=False)
        
        return le # Return encoder to know classes later if needed (though we infer dynamic)

# ==========================================
# Phase 5: Inference
# ==========================================
class InferenceEngine:
    def __init__(self, symbol, mock_mode=False):
        self.symbol = symbol
        self.mock_mode = mock_mode
        self.paths = Config.get_paths(symbol)
        
    def load_model(self, timeframe_name):
        # Priority: ONNX -> JSON
        onnx_path = self.paths['model_w1_onnx'] if timeframe_name == "W1" else self.paths['model_d1_onnx']
        json_path = self.paths['model_w1_json'] if timeframe_name == "W1" else self.paths['model_d1_json']
        
        if ONNX_INFERENCE_AVAILABLE and os.path.exists(onnx_path):
            try:
                session = ort.InferenceSession(onnx_path)
                return ("ONNX", session)
            except: pass
            
        if os.path.exists(json_path):
            model = XGBClassifier()
            model.load_model(json_path)
            # Need to know classes mapping? 
            # XGBoost raw prediction gives probabilities or class index. 
            # Ideally we saved classes_ map. For now assume standard 0..7
            # We will return the raw index or class string if we had mapping.
            # In 'Universal' we didn't save mapping file. 
            # For this script, let's assume standard mapping:
            # But the mapping depends on LabelEncoder order. 
            # Workaround: Re-fit LabelEncoder on known classes to get same order? 
            # Or just return Index.
            return ("XGB", model)
            
        return (None, None)

    def predict(self, model_tuple, row, le_classes=None):
        m_type, model = model_tuple
        
        features = [
            row['RSI'], row['MACD_Main'], row['MACD_Hist'],
            row['Pct_Dist_EMA10'], row['Pct_Dist_EMA25'],
            row['Slope_EMA10'], row['Slope_EMA25']
        ]
        
        if m_type == "ONNX":
            input_name = model.get_inputs()[0].name
            # Ensure float32
            data = np.array([features], dtype=np.float32)
            pred = model.run(None, {input_name: data})[0][0]
            if le_classes is not None and pred < len(le_classes):
                return le_classes[int(pred)]
            return str(pred)
            
        elif m_type == "XGB":
            data = np.array([features])
            pred = model.predict(data)[0]
            if le_classes is not None and pred < len(le_classes):
                return le_classes[int(pred)]
            return str(pred)
            
        return "N/A"

    def run(self, loader, classes_map=None):
        print(f"\nRunning Inference for {self.symbol}...")
        
        # 1. Fetch Live Data
        df_mn1 = loader.fetch_data(Config.TIMEFRAME_MN1, 200)
        df_w1 = loader.fetch_data(Config.TIMEFRAME_W1, 200)
        df_d1 = loader.fetch_data(Config.TIMEFRAME_D1, 200)
        
        if df_mn1 is None or df_w1 is None or df_d1 is None:
            print("Failed to fetch data for inference.")
            return

        df_mn1 = loader.calculate_indicators(df_mn1)
        df_w1 = loader.calculate_indicators(df_w1)
        df_d1 = loader.calculate_indicators(df_d1)
        
        # 2. Monthly Status
        mn_status = MonthlyClassifier.classify(df_mn1.iloc[-1])
        
        # 3. Weekly Prediction
        w_model = self.load_model("W1")
        if w_model[0]:
            w_pred = self.predict(w_model, df_w1.iloc[-1], classes_map)
        else:
            w_pred = "No Model"
            
        # 4. Daily Prediction
        d_model = self.load_model("D1")
        if d_model[0]:
            d_pred = self.predict(d_model, df_d1.iloc[-1], classes_map)
        else:
            d_pred = "No Model"
            
        # 5. Output
        print("\n" + "="*40)
        print(f" GOLD FUTURES ELLIOTT WAVE CLASSIFIER ")
        print("="*40)
        print(f"Symbol  : {self.symbol}")
        print(f"Monthly : {mn_status}")
        print(f"Weekly  : Wave {w_pred}")
        print(f"Daily   : Wave {d_pred}")
        print("="*40)
        
        # 6. Recommendation
        self.print_advice(mn_status, w_pred, d_pred)

    def print_advice(self, m, w, d):
        print(">> ADVICE:")
        if "Bullish" in m and str(d) in ['3', '5']:
            print("   Major Trend UP. Daily is Impulse. BUY on dips.")
        elif str(d) == 'C' or str(d) == 'A':
            print("   Daily Correction active. WAITING / SHORT term Sell.")
        elif str(d) == '4':
            print("   Profit Taking (Wave 4). Wait for support to Buy.")
        elif str(w) == '3' and str(d) in ['1', '2']:
             print("   Weekly Strong. Daily Reversal/Retest. GOOD BUY spot.")
        else:
            print("   Mixed Signals. Follow lower timeframe Price Action.")

# ==========================================
# Main
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Gold Futures Elliott Wave Classifier")
    parser.add_argument("--symbol", type=str, default=Config.TARGET_SYMBOL, help="Target Symbol")
    parser.add_argument("--mock", action="store_true", help="Run in Mock/Offline Mode")
    args = parser.parse_args()
    
    symbol = args.symbol
    print(f"Starting Engine for {symbol} (Mock={args.mock})")
    
    loader = DataLoader(symbol, mock_mode=args.mock)
    
    # 1. Fetch & Train Pipeline
    # Usually we might want to separate 'Train' from 'Run', but request implies a script that does it all or is prepared to.
    # To be efficient, let's fetch 'Training Data' (Long history) first.
    
    print("\n--- Phase 1-4: Data & Training ---")
    
    # Fetch Long History
    df_w1_hist = loader.fetch_data(Config.TIMEFRAME_W1, Config.COUNT_W1)
    df_d1_hist = loader.fetch_data(Config.TIMEFRAME_D1, Config.COUNT_D1)
    
    classes_map = None
    
    if df_w1_hist is not None and df_d1_hist is not None:
        df_w1_hist = loader.calculate_indicators(df_w1_hist)
        df_d1_hist = loader.calculate_indicators(df_d1_hist)
        
        # Label
        df_w1_hist = LabelGenerator.create_wave_labels(df_w1_hist)
        df_d1_hist = LabelGenerator.create_wave_labels(df_d1_hist)
        
        # Train
        trainer = ModelTrainer(symbol)
        le = trainer.train(df_w1_hist, "W1")
        trainer.train(df_d1_hist, "D1")
        
        if le:
            classes_map = le.classes_
            
    # 2. Inference Phase
    print("\n--- Phase 5: Inference ---")
    engine = InferenceEngine(symbol, mock_mode=args.mock)
    engine.run(loader, classes_map)
    
    if not args.mock:
        mt5.shutdown()

if __name__ == "__main__":
    main()
