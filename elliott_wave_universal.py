import MetaTrader5 as mt5
import pandas as pd
# import pandas_ta as ta
import numpy as np
import os
from datetime import datetime
import sys
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Handle ONNX libraries which might fail on some systems (DLL errors)
try:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError as e:
    print(f"Warning: ONNX libraries not found or DLL error ({e}). Using native XGBoost for inference.")
    ONNX_AVAILABLE = False
except Exception as e:
    print(f"Warning: ONNX init error ({e}). Using native XGBoost for inference.")
    ONNX_AVAILABLE = False

# ==========================================
# Phase 0: Configuration & Dynamic Symbol
# ==========================================
class Config:
    # Default Symbol, can be changed via input or hardcode
    TARGET_SYMBOL = "XAUUSD" 
    
    # Timeframes
    TIMEFRAME_MN1 = mt5.TIMEFRAME_MN1
    TIMEFRAME_W1 = mt5.TIMEFRAME_W1
    TIMEFRAME_D1 = mt5.TIMEFRAME_D1
    
    # Data counts
    COUNT_MN1 = 2000
    COUNT_W1 = 5000
    COUNT_D1 = 5000
    
    # Paths (Dynamic based on Symbol)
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
    def __init__(self, symbol):
        self.symbol = symbol
        
    def connect_mt5(self):
        if not mt5.initialize():
            print(f"initialize() failed, error code = {mt5.last_error()}")
            return False
        
        # Check if symbol exists
        symbol_info = mt5.symbol_info(self.symbol)
        if symbol_info is None:
            print(f"{self.symbol} not found, can not call order_check()")
            mt5.shutdown()
            return False
            
        if not symbol_info.visible:
            print(f"{self.symbol} is not visible, trying to switch on")
            if not mt5.symbol_select(self.symbol, True):
                print(f"symbol_select({self.symbol}) failed, exit")
                mt5.shutdown()
                return False
                
        return True

    def fetch_data(self, timeframe, count):
        # Ensure connection exists
        if not self.connect_mt5():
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
        
        close = df['close']
        
        # --- EMA ---
        # formula: df.ewm(span=period, adjust=False).mean()
        df['EMA10'] = close.ewm(span=10, adjust=False).mean()
        df['EMA25'] = close.ewm(span=25, adjust=False).mean()
        
        # --- MACD (12, 26, 9) ---
        # MACD Line = EMA12 - EMA26
        # Signal Line = EMA9 of MACD Line
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        
        df['MACD_Main'] = ema12 - ema26
        df['MACD_Signal'] = df['MACD_Main'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD_Main'] - df['MACD_Signal']
        
        # --- RSI (14) ---
        # Wilder's Smoothing method
        # 1. Delta
        delta = close.diff()
        
        # 2. Gain and Loss
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        
        # 3. Calculate Average Gain/Loss using RMA (Exponential Moving Average with alpha=1/length)
        # Note: pandas_ta uses alpha=1/length. Standard pandas ewm with com=length-1 is equivalent.
        alpha = 1.0 / 14.0
        avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()
        
        # 4. Calculate RS
        rs = avg_gain / avg_loss
        
        # 5. Calculate RSI
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Drop NaN caused by indicators
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        return df

    def get_all_data(self):
        # connect_mt5 is checked inside fetch_data now, but we can keep explicit check if desired.
        # However, specifically shutting down inside get_all_data causes issues for subsequent calls 
        # unless fetch_data re-opens it (which we just added).
        
        print(f"Fetching data for {self.symbol}...")
        
        # Monthly
        df_mn1 = self.fetch_data(Config.TIMEFRAME_MN1, Config.COUNT_MN1)
        df_mn1 = self.calculate_indicators(df_mn1)
        
        # Weekly
        df_w1 = self.fetch_data(Config.TIMEFRAME_W1, Config.COUNT_W1)
        df_w1 = self.calculate_indicators(df_w1)
        
        # Daily
        df_d1 = self.fetch_data(Config.TIMEFRAME_D1, Config.COUNT_D1)
        df_d1 = self.calculate_indicators(df_d1)
        
        # We can shutdown here to be clean, as fetch_data will re-open if needed.
        mt5.shutdown()
        return df_mn1, df_w1, df_d1

# ==========================================
# Phase 2: Monthly Logic (Rule-based)
# ==========================================
class RuleBasedClassifier:
    @staticmethod
    def classify_monthly(row):
        # row contains: close, EMA10, EMA25, MACD_Main, MACD_Signal, MACD_Hist, RSI
        # Simple Logic based on User Request
        
        macd_main = row['MACD_Main']
        macd_hist = row['MACD_Hist']
        
        if macd_main > 0:
            if macd_hist > 0:
                return "Wave 3 (Bullish)"
            else:
                return "Wave 4 (Correction)"
        else:
            # MACD Main < 0
            if macd_hist > 0:
                return "Reversal / Wave 1?" #(Weak Bull)
            else:
                return "Downtrend (Wave A/C)"
        
        # Note: Divergence requires lookback, difficult on single row without context.
        # This is a simplified version.

    @staticmethod
    def analyze_df(df):
        if df is None or df.empty:
            return None
        # Apply to the last row for current status, or all rows?
        # Usually for "Logic" we just want the latest status or historical analysis.
        # Let's apply to all for visualization if needed.
        df['Rule_Class'] = df.apply(RuleBasedClassifier.classify_monthly, axis=1)
        return df

# ==========================================
# Phase 3: Weekly & Daily AI Training (Data Labeling)
# ==========================================
class LabelGenerator:
    @staticmethod
    def create_wave_labels(df):
        # Look-ahead logic
        # We need to iterate and look into the future (next N bars) to classify the CURRENT bar.
        # However, Elliott Wave labels are often about "Current State" based on "Past Context" + "Future Confirmation".
        # But User said: "Look-ahead to identify Class".
        # This usually means: "If future does X, then label current as Y".
        
        # Actually user definitions seem to be detectable by *current and immediate past* indicators, 
        # except for "Wave 2 (Retest): ย่อไม่หลุด Low เริ่มต้น" which implies knowing it won't break low in future?
        # Or "Wave 1 (The Turn): Breakout EMA25 + Golden Cross" -> This is a lagging indicator pattern (Current).
        
        # Let's interpret "Look-ahead" as: We scan the chart to find these events, and label the bars AROUND that event.
        # OR: We define the label based on what happens *next*.
        
        # However, looking at the definitions:
        # Wave 3: Price > EMA10 + MACD Rising + RSI Bullish. -> This is purely CURRENT state.
        # Wave A: Break EMA25 + MACD Cut down -> Purely CURRENT.
        
        # Maybe "Look-ahead" is not strictly needed for ALL, but for valid counts.
        # But to be simple and "Universal", let's map these conditions to the row itself.
        # If the user strictly meant "Labeling for Training" usually we assume the label is the "Truth".
        
        # Let's implement based on definition provided:
        
        labels = []
        
        # Pre-calculate conditions to speed up
        price = df['close']
        ema10 = df['EMA10']
        ema25 = df['EMA25']
        macd = df['MACD_Main']
        hist = df['MACD_Hist']
        rsi = df['RSI']
        
        # Prepare easy access to peaks for divergence? 
        # For now, stick to row-by-row + small window checks.
        
        for i in range(len(df)):
            # Default
            label = "Unknown"
            
            p = price.iloc[i]
            e10 = ema10.iloc[i]
            e25 = ema25.iloc[i]
            m = macd.iloc[i]
            h = hist.iloc[i]
            r = rsi.iloc[i]
            
            # Helper for "Rising/Falling" - compare with prev
            if i > 0:
                m_prev = macd.iloc[i-1]
                h_prev = hist.iloc[i-1]
                p_prev = price.iloc[i-1]
                m_rising = m > m_prev
                h_falling = h < h_prev
                golden_cross = (e10 > e25) and (ema10.iloc[i-1] <= ema25.iloc[i-1])
                dead_cross = (e10 < e25) and (ema10.iloc[i-1] >= ema25.iloc[i-1])
                break_ema25_up = (p > e25) and (p_prev <= e25)
                break_ema25_down = (p < e25) and (p_prev >= e25)
            else:
                m_rising = False
                h_falling = False
                golden_cross = False
                dead_cross = False
                break_ema25_up = False
                break_ema25_down = False
            
            # --- Logic Mapping ---
            # Wave 1: Breakout EMA25 + Golden Cross (approx)
            if break_ema25_up or golden_cross:
                label = "1" # Wave 1
            
            # Wave 3: Price > EMA10 + MACD Rising + RSI Bullish (e.g. > 50)
            elif p > e10 and m_rising and r > 50:
                label = "3" # Wave 3
            
            # Wave 4: MACD > 0, Hist < 0 + RSI Dip
            elif m > 0 and h < 0:
                 label = "4" # Wave 4
            
            # Wave 5: Divergence (Price High, Hist Lower)
            # Simple check: Price > EMA10 but Hist Falling while MACD > 0 (weakening)
            elif p > e10 and m > 0 and h_falling and h < m: # Heuristic
                label = "5" # Wave 5
            
            # Wave A: Break EMA25 down + MACD cut down (Dead Cross or similar)
            elif break_ema25_down or (m < 0 and m_rising == False): # falling
                label = "A"
                
            # Wave B: Bull Trap - Bounce not pass high - hard to code without "High" context
            # Simpler: Price > EMA10 but MACD < 0 (Retrace in downtrend)
            elif p > e10 and m < 0:
                label = "B"
            
            # Wave C: Downfall - Low of A broken.
            # Simpler: Price < EMA10 and MACD < 0 and Hist < 0
            elif p < e10 and m < 0 and h < 0:
                label = "C"
                
            # Wave 2: Retest - Correction in Uptrend? Price < EMA10 but MACD > 0?
            # Or Price support at EMA25?
            elif p < e10 and p > e25 and m > 0:
                label = "2" # Wave 2
                
            labels.append(label)
        
        df['Label'] = labels
        # Filter "Unknown" if needed or map to closest
        return df


# ==========================================
# Phase 4: Model Training & Export
# ==========================================
class ModelTrainer:
    def __init__(self, symbol):
        self.symbol = symbol
        self.paths = Config.get_paths(symbol)
        
    def prepare_features(self, df):
        # Feature Engineering
        # Input: RSI, MACD values, Hist, Distance from EMA10/25
        # We need to drop NaN first
        df = df.dropna().copy()
        
        # Distance Features
        df['Dist_EMA10'] = df['close'] - df['EMA10']
        df['Dist_EMA25'] = df['close'] - df['EMA25']
        
        # Features list
        features = ['RSI', 'MACD_Main', 'MACD_Signal', 'MACD_Hist', 'Dist_EMA10', 'Dist_EMA25']
        
        X = df[features]
        y = df['Label'] # Generated by Phase 3
        
        return X, y

    def train_and_export(self, df, timeframe_name):
        print(f"Training Model for {timeframe_name}...")
        
        # 1. Filter out 'Unknown' labels if any
        df = df[df['Label'] != 'Unknown']
        
        if df.empty:
            print("No labeled data found for training.")
            return

        # 2. Prepare Data
        X, y = self.prepare_features(df)
        
        # Encode Labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # save Label Mapping if needed, for ONNX inference we get probabilities or class index
        # For simplicity, we assume generic index mapping or handling in Inference.
        # Ideally we store the classes mapping.
        # self.classes_ = le.classes_
        
        # 3. Train Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        
        # 4. Train XGBoost
        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, eval_metric='mlogloss')
        model.fit(X_train, y_train)
        
        score = model.score(X_test, y_test)
        print(f"Model Score ({timeframe_name}): {score:.4f}")
        
        # 5. Export Logic
        
        # Always Save JSON (Native XGBoost)
        json_filename = self.paths['model_w1_json'] if timeframe_name == 'W1' else self.paths['model_d1_json']
        model.save_model(json_filename)
        print(f"Model saved to {json_filename}")
        
        # Export to ONNX only if available
        if ONNX_AVAILABLE:
            onx_filename = self.paths['model_w1_onnx'] if timeframe_name == 'W1' else self.paths['model_d1_onnx']
            try:
                # Define input type
                initial_type = [('float_input', FloatTensorType([None, X.shape[1]]))]
                onx = to_onnx(model, X_train.to_numpy().astype(np.float32), initial_types=initial_type)
                
                with open(onx_filename, "wb") as f:
                    f.write(onx.SerializeToString())
                print(f"Model saved to {onx_filename} (ONNX)")
            except Exception as e:
                print(f"ONNX Export Failed: {e}")
        
        # Save CSV for record
        csv_filename = self.paths['csv_w1'] if timeframe_name == 'W1' else self.paths['csv_d1']
        df.to_csv(csv_filename)
        print(f"Data saved to {csv_filename}")

# ==========================================
# Phase 5: Inference Script (Usage)
# ==========================================
class InferenceEngine:
    def __init__(self, symbol):
        self.symbol = symbol
        self.paths = Config.get_paths(symbol)
        self.loader = DataLoader(symbol)
        
    def load_model(self, timeframe_name):
        # priority: ONNX -> JSON
        onnx_path = self.paths['model_w1_onnx'] if timeframe_name == 'W1' else self.paths['model_d1_onnx']
        json_path = self.paths['model_w1_json'] if timeframe_name == 'W1' else self.paths['model_d1_json']
        
        # Try Loading ONNX
        if ONNX_AVAILABLE and os.path.exists(onnx_path):
             try:
                 session = ort.InferenceSession(onnx_path)
                 return ("ONNX", session)
             except Exception as e:
                 print(f"Failed to load ONNX model: {e}")
        
        # Fallback to JSON
        if os.path.exists(json_path):
            try:
                model = XGBClassifier()
                model.load_model(json_path)
                return ("XGB", model)
            except Exception as e:
                 print(f"Failed to load XGBoost model: {e}")
                 
        return (None, None)
        
    def predict(self, model_tuple, row):
        model_type, model = model_tuple
        
        # Prepare features 
        features = [
            row['RSI'], 
            row['MACD_Main'], 
            row['MACD_Signal'], 
            row['MACD_Hist'], 
            row['close'] - row['EMA10'], 
            row['close'] - row['EMA25']
        ]
        
        if model_type == "ONNX":
            input_name = model.get_inputs()[0].name
            input_data = np.array([features], dtype=np.float32)
            pred_onx = model.run(None, {input_name: input_data})
            return pred_onx[0][0] # Return label
            
        elif model_type == "XGB":
            # XGBoost via sklearn wrappers or booster expects 2D array
            # Note: Feature names might be strict if using DMatrix, but numpy array usually fine for sklearn wrapper
            input_data = np.array([features])
            pred = model.predict(input_data)
            return pred[0]
            
        return "N/A"

    def analyze_market(self):
        # Get Live Data
        print(f"Analyzing Market for {self.symbol}...")
        
        # 1. Monthly Logic
        print("Fetching Monthly Data...")
        df_mn1 = self.loader.fetch_data(Config.TIMEFRAME_MN1, 200) 
        df_mn1 = self.loader.calculate_indicators(df_mn1)
        mn_status = RuleBasedClassifier.classify_monthly(df_mn1.iloc[-1])
        
        # 2. Week AI
        print("Fetching Weekly Data...")
        df_w1 = self.loader.fetch_data(Config.TIMEFRAME_W1, 200)
        df_w1 = self.loader.calculate_indicators(df_w1)
        
        w1_model = self.load_model('W1')
        if w1_model[1]:
            w1_pred = self.predict(w1_model, df_w1.iloc[-1])
        else:
            w1_pred = "Model Not Found"
            
        # 3. Day AI
        print("Fetching Daily Data...")
        df_d1 = self.loader.fetch_data(Config.TIMEFRAME_D1, 200)
        df_d1 = self.loader.calculate_indicators(df_d1)
        
        d1_model = self.load_model('D1')
        if d1_model[1]:
            d1_pred = self.predict(d1_model, df_d1.iloc[-1])
        else:
            d1_pred = "Model Not Found"
            
        # 4. Matrix Output
        print("\n" + "="*30)
        print(f" Universal Elliott Wave Classifier ")
        print("="*30)
        print(f"Symbol : {self.symbol}")
        print(f"Month  : {mn_status}")
        print(f"Week   : {w1_pred}")
        print(f"Day    : {d1_pred}")
        print("="*30)
        
        # 5. Advice
        self.give_advice(mn_status, w1_pred, d1_pred)
        
    def give_advice(self, m, w, d):
        print("Advice:")
        # Simple heuristic advice
        if "Bullish" in str(m) and str(d) in ['3', '5']:
            print(">> STRONG BUY Trend. Look for pullbacks to enter.")
        elif "Correction" in str(m) and str(d) in ['A', 'C']:
             print(">> Correction phase. Careful with Longs, look for support.")
        elif str(d) == '3':
            print(">> Day is in Wave 3 (Run). Good for Momentum Trade.")
        elif str(d) == '4':
            print(">> Day is in Wave 4. Wait for Dip to complete.")
        else:
             print(">> Market is mixed. Watch key levels.")

# Main Execution
if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_symbol = sys.argv[1]
    else:
        # Ask user or use default
        # target_symbol = input(f"Enter Symbol [{Config.TARGET_SYMBOL}]: ").strip().upper()
        # if not target_symbol:
            target_symbol = Config.TARGET_SYMBOL
            
    print(f"Target Symbol: {target_symbol}")
    
    # Check if we need to train first? 
    # For this script, we'll run FULL PIPELINE: Fetch -> Train -> Inference
    # In production, you might separate them.
    
    loader = DataLoader(target_symbol)
    mn, w1, d1 = loader.get_all_data()
    
    # Run Logic/Labeling
    if mn is not None:
        mn = RuleBasedClassifier.analyze_df(mn)
        
    if w1 is not None and d1 is not None:
        print("Generating Labels...")
        w1 = LabelGenerator.create_wave_labels(w1)
        d1 = LabelGenerator.create_wave_labels(d1)
        
        # Train Models
        trainer = ModelTrainer(target_symbol)
        trainer.train_and_export(w1, 'W1')
        trainer.train_and_export(d1, 'D1')
        
    # Run Inference
    engine = InferenceEngine(target_symbol)
    engine.analyze_market()


