//+------------------------------------------------------------------+
//|                                      Nipon_Elliott_Wave_Pro.mq5  |
//|                                 Elliott Wave Indicator by Niphon |
//|                                 Label-based wave identification  |
//+------------------------------------------------------------------+
#property copyright "Niphon Elliott Wave Pro"
#property link      ""
#property version   "1.10"
#property indicator_chart_window
#property indicator_plots 0  // No plots, only text objects

//--- Input Parameters
input int    InpEmaShort    = 10;       // Short EMA Period
input int    InpEmaLong     = 25;       // Long EMA Period
input int    InpRsiPeriod   = 14;       // RSI Period
input int    InpMacdFast    = 12;       // MACD Fast EMA
input int    InpMacdSlow    = 26;       // MACD Slow EMA
input int    InpMacdSignal  = 9;        // MACD Signal Period
input color  InpLabelColor  = clrWhite; // Label Color
input int    InpFontSize    = 12;       // Font Size
input bool   InpShowDebug   = true;     // Show Debug Messages

//--- Wave States Enum
enum ENUM_WAVE_STATE
{
   WAVE_NONE = 0,
   WAVE_1,
   WAVE_2,
   WAVE_3,
   WAVE_4,
   WAVE_5,
   WAVE_A,
   WAVE_B,
   WAVE_C
};

//--- Indicator Handles
int handleEmaShort;
int handleEmaLong;
int handleRsi;
int handleMacd;

//--- State Machine Variables
ENUM_WAVE_STATE CurrentWave = WAVE_NONE;
double WaveA_Low = 0;
double Wave5_High = 0;
double Wave3_High = 0;
double Wave3_MACD = 0;
double Wave1_StartLow = 0;
double WaveA_MACD = 0;
int    WaveCounter = 0;  // Global counter for unique object names

//--- Object prefix for cleanup
string ObjPrefix = "EW_";

//+------------------------------------------------------------------+
//| Custom indicator initialization function                          |
//+------------------------------------------------------------------+
int OnInit()
{
   //--- Create indicator handles
   handleEmaShort = iMA(_Symbol, PERIOD_CURRENT, InpEmaShort, 0, MODE_EMA, PRICE_CLOSE);
   handleEmaLong  = iMA(_Symbol, PERIOD_CURRENT, InpEmaLong, 0, MODE_EMA, PRICE_CLOSE);
   handleRsi      = iRSI(_Symbol, PERIOD_CURRENT, InpRsiPeriod, PRICE_CLOSE);
   handleMacd     = iMACD(_Symbol, PERIOD_CURRENT, InpMacdFast, InpMacdSlow, InpMacdSignal, PRICE_CLOSE);
   
   if(handleEmaShort == INVALID_HANDLE || handleEmaLong == INVALID_HANDLE ||
      handleRsi == INVALID_HANDLE || handleMacd == INVALID_HANDLE)
   {
      Print("Error creating indicator handles!");
      return(INIT_FAILED);
   }
   
   Print("Nipon Elliott Wave Pro initialized successfully!");
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Custom indicator deinitialization function                        |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   //--- Release indicator handles
   if(handleEmaShort != INVALID_HANDLE) IndicatorRelease(handleEmaShort);
   if(handleEmaLong != INVALID_HANDLE)  IndicatorRelease(handleEmaLong);
   if(handleRsi != INVALID_HANDLE)      IndicatorRelease(handleRsi);
   if(handleMacd != INVALID_HANDLE)     IndicatorRelease(handleMacd);
   
   //--- Delete all created objects
   ObjectsDeleteAll(0, ObjPrefix);
   Print("Nipon Elliott Wave Pro removed. Objects deleted.");
}

//+------------------------------------------------------------------+
//| Custom indicator iteration function                               |
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &sentiment[])
{
   //--- Check for minimum bars
   if(rates_total < InpEmaLong + 50)
      return(0);
   
   //--- Set arrays as series (index 0 = current bar, newest)
   ArraySetAsSeries(time, true);
   ArraySetAsSeries(open, true);
   ArraySetAsSeries(high, true);
   ArraySetAsSeries(low, true);
   ArraySetAsSeries(close, true);
   
   //--- Indicator buffers
   double emaShort[], emaLong[], rsi[], macdMain[], macdSignal[];
   
   //--- Copy indicator data
   int copied1 = CopyBuffer(handleEmaShort, 0, 0, rates_total, emaShort);
   int copied2 = CopyBuffer(handleEmaLong, 0, 0, rates_total, emaLong);
   int copied3 = CopyBuffer(handleRsi, 0, 0, rates_total, rsi);
   int copied4 = CopyBuffer(handleMacd, 0, 0, rates_total, macdMain);
   int copied5 = CopyBuffer(handleMacd, 1, 0, rates_total, macdSignal);
   
   if(copied1 <= 0 || copied2 <= 0 || copied3 <= 0 || copied4 <= 0 || copied5 <= 0)
   {
      if(InpShowDebug) Print("Waiting for indicator data...");
      return(0);
   }
   
   ArraySetAsSeries(emaShort, true);
   ArraySetAsSeries(emaLong, true);
   ArraySetAsSeries(rsi, true);
   ArraySetAsSeries(macdMain, true);
   ArraySetAsSeries(macdSignal, true);
   
   //--- Calculate starting position
   int start;
   if(prev_calculated == 0)
   {
      start = rates_total - InpEmaLong - 50;
      CurrentWave = WAVE_NONE;
      WaveA_Low = 0;
      Wave5_High = 0;
      Wave3_High = 0;
      Wave3_MACD = 0;
      Wave1_StartLow = 0;
      WaveA_MACD = 0;
      WaveCounter = 0;
      ObjectsDeleteAll(0, ObjPrefix);
      if(InpShowDebug) Print("Starting fresh calculation from bar ", start);
   }
   else
   {
      start = rates_total - prev_calculated + 1;
      if(start < 2) start = 2;
   }
   
   //--- Main loop - process from oldest to newest (high index to low index when AsSeries)
   for(int i = start; i >= 1; i--)
   {
      //--- Boundary check
      if(i + 1 >= rates_total) continue;
      
      //--- Get current bar values
      double curClose = close[i];
      double curHigh = high[i];
      double curLow = low[i];
      double curEmaShort = emaShort[i];
      double curEmaLong = emaLong[i];
      double curRsi = rsi[i];
      double curMacd = macdMain[i];
      double curSignal = macdSignal[i];
      
      //--- Get previous bar values for crossover detection
      double prvClose = close[i+1];
      double prvEmaLong = emaLong[i+1];
      double prvMacd = macdMain[i+1];
      double prvSignal = macdSignal[i+1];
      
      //--- Detect wave transitions
      ENUM_WAVE_STATE newWave = DetectWaveState(
         curClose, curHigh, curLow,
         curEmaShort, curEmaLong,
         curRsi, curMacd, curSignal,
         prvClose, prvEmaLong, prvMacd, prvSignal);
      
      //--- If wave state changed, create label
      if(newWave != WAVE_NONE && newWave != CurrentWave)
      {
         WaveCounter++;
         CreateWaveLabel(newWave, time[i], curHigh, curLow, WaveCounter);
         
         if(InpShowDebug)
         {
            Print("Wave ", GetWaveName(newWave), " detected at bar ", i, 
                  " Time: ", TimeToString(time[i]),
                  " Close: ", curClose,
                  " EMA10: ", curEmaShort,
                  " EMA25: ", curEmaLong,
                  " MACD: ", curMacd);
         }
         
         CurrentWave = newWave;
      }
   }
   
   return(rates_total);
}

//+------------------------------------------------------------------+
//| Detect current wave state based on conditions                     |
//+------------------------------------------------------------------+
ENUM_WAVE_STATE DetectWaveState(
   double curClose, double curHigh, double curLow,
   double curEmaShort, double curEmaLong,
   double curRsi, double curMacd, double curSignal,
   double prvClose, double prvEmaLong, double prvMacd, double prvSignal)
{
   //--- MACD crossover detection
   bool macdCrossUp = (prvMacd <= prvSignal && curMacd > curSignal);
   bool macdCrossDown = (prvMacd >= prvSignal && curMacd < curSignal);
   
   //--- MACD above/below signal (relaxed condition)
   bool macdAboveSignal = (curMacd > curSignal);
   bool macdBelowSignal = (curMacd < curSignal);
   
   //--- Price crossing EMA25
   bool priceAboveEma25 = (curClose > curEmaLong);
   bool priceBelowEma25 = (curClose < curEmaLong);
   bool closeCrossAboveEma25 = (prvClose <= prvEmaLong && curClose > curEmaLong);
   bool closeCrossBelowEma25 = (prvClose >= prvEmaLong && curClose < curEmaLong);
   
   //--- Wave detection based on current state
   switch(CurrentWave)
   {
      case WAVE_NONE:
         //--- Wave 1: Price above EMA25 + MACD crosses Signal up OR MACD above Signal
         //--- Relaxed: Price crosses above EMA25 with MACD positive momentum
         if(closeCrossAboveEma25 && macdAboveSignal)
         {
            Wave1_StartLow = curLow;
            return WAVE_1;
         }
         //--- Alternative: Already above EMA25 with MACD cross up
         if(priceAboveEma25 && macdCrossUp)
         {
            Wave1_StartLow = curLow;
            return WAVE_1;
         }
         break;
         
      case WAVE_1:
         //--- Wave 2: Pullback but not below Wave 1 start low
         if(curClose < curEmaShort && curLow > Wave1_StartLow)
         {
            return WAVE_2;
         }
         //--- Check for Wave 3 conditions directly (skip Wave 2 if strong momentum)
         if(curClose > curEmaShort && curEmaShort > curEmaLong && curMacd > 0 && curRsi > 50)
         {
            Wave3_High = curHigh;
            Wave3_MACD = curMacd;
            return WAVE_3;
         }
         break;
         
      case WAVE_2:
         //--- Wave 3: Strong impulse - Price > EMA10 > EMA25, MACD > 0, RSI > 50
         if(curClose > curEmaShort && curEmaShort > curEmaLong && curMacd > 0 && curRsi > 50)
         {
            Wave3_High = curHigh;
            Wave3_MACD = curMacd;
            return WAVE_3;
         }
         break;
         
      case WAVE_3:
         //--- Update Wave 3 peak values
         if(curHigh > Wave3_High)
         {
            Wave3_High = curHigh;
            Wave3_MACD = curMacd;
         }
         //--- Wave 4: Correction - Close < EMA10, Close > EMA25, MACD > 0
         if(curClose < curEmaShort && curClose > curEmaLong && curMacd > 0)
         {
            return WAVE_4;
         }
         break;
         
      case WAVE_4:
         //--- Wave 5: New High with Bearish Divergence (Price Higher High, MACD Lower High)
         if(curHigh > Wave3_High && curMacd < Wave3_MACD && curMacd > 0)
         {
            Wave5_High = curHigh;
            return WAVE_5;
         }
         //--- Or continue Wave 3 if making new highs with strong momentum
         if(curClose > curEmaShort && curEmaShort > curEmaLong && curMacd > Wave3_MACD)
         {
            Wave3_High = curHigh;
            Wave3_MACD = curMacd;
            return WAVE_3;
         }
         //--- Wave 5 alternative: Price making new high above Wave3 without strict divergence
         if(curHigh > Wave3_High && curClose > curEmaShort)
         {
            Wave5_High = curHigh;
            return WAVE_5;
         }
         break;
         
      case WAVE_5:
         //--- Update Wave 5 peak
         if(curHigh > Wave5_High)
         {
            Wave5_High = curHigh;
         }
         //--- Wave A: Price breaks below EMA25 + MACD < 0
         if(curClose < curEmaLong && curMacd < 0)
         {
            WaveA_Low = curLow;
            WaveA_MACD = curMacd;
            return WAVE_A;
         }
         //--- Wave A alternative: Price breaks below EMA25 with MACD crossing down
         if(closeCrossBelowEma25 && macdBelowSignal)
         {
            WaveA_Low = curLow;
            WaveA_MACD = curMacd;
            return WAVE_A;
         }
         break;
         
      case WAVE_A:
         //--- Track Wave A lowest point
         if(curLow < WaveA_Low)
         {
            WaveA_Low = curLow;
            WaveA_MACD = curMacd;
         }
         //--- Wave B: Bounce back (Close > EMA25 or MACD crosses up) but High < Wave 5 High
         if((curClose > curEmaLong || macdCrossUp) && curHigh < Wave5_High)
         {
            return WAVE_B;
         }
         //--- Wave B alternative: Price bounces above EMA10
         if(curClose > curEmaShort && curHigh < Wave5_High)
         {
            return WAVE_B;
         }
         break;
         
      case WAVE_B:
         //--- Wave C Condition 1: Breakout - Price breaks below Wave A Low
         if(curLow < WaveA_Low && curMacd < WaveA_MACD)
         {
            return WAVE_C;
         }
         //--- Wave C Condition 2: Bullish Divergence - New Low but MACD/RSI Higher Low
         if(curLow < WaveA_Low && curMacd > WaveA_MACD)
         {
            return WAVE_C;
         }
         //--- Wave C Condition 3: Simply breaking Wave A Low
         if(curLow < WaveA_Low)
         {
            return WAVE_C;
         }
         //--- Back to Wave A if price falls again but not breaking WaveA_Low yet
         if(curClose < curEmaLong && curMacd < 0)
         {
            if(curLow < WaveA_Low)
            {
               WaveA_Low = curLow;
               WaveA_MACD = curMacd;
            }
            return WAVE_A;
         }
         break;
         
      case WAVE_C:
         //--- Reset to look for new Wave 1 after Wave C completes
         if(closeCrossAboveEma25 && macdAboveSignal)
         {
            Wave1_StartLow = curLow;
            return WAVE_1;
         }
         if(priceAboveEma25 && macdCrossUp)
         {
            Wave1_StartLow = curLow;
            return WAVE_1;
         }
         break;
   }
   
   return WAVE_NONE;
}

//+------------------------------------------------------------------+
//| Create text label for wave on chart                               |
//+------------------------------------------------------------------+
void CreateWaveLabel(ENUM_WAVE_STATE wave, datetime time, double high, double low, int counter)
{
   string waveName = GetWaveName(wave);
   string objName = ObjPrefix + IntegerToString(counter) + "_" + waveName;
   
   //--- Calculate offset based on symbol digits (for proper spacing)
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double offset = point * 50;  // 50 points offset
   
   //--- Determine position (above or below candle)
   double price;
   ENUM_ANCHOR_POINT anchor;
   
   //--- Wave 1, 3, 5, B - Above candle (at High)
   //--- Wave 2, 4, A, C - Below candle (at Low)
   if(wave == WAVE_1 || wave == WAVE_3 || wave == WAVE_5 || wave == WAVE_B)
   {
      price = high + offset;
      anchor = ANCHOR_LOWER;
   }
   else
   {
      price = low - offset;
      anchor = ANCHOR_UPPER;
   }
   
   //--- Delete existing object if any
   ObjectDelete(0, objName);
   
   //--- Create text object
   if(ObjectCreate(0, objName, OBJ_TEXT, 0, time, price))
   {
      ObjectSetString(0, objName, OBJPROP_TEXT, waveName);
      ObjectSetString(0, objName, OBJPROP_FONT, "Arial Bold");
      ObjectSetInteger(0, objName, OBJPROP_FONTSIZE, InpFontSize);
      ObjectSetInteger(0, objName, OBJPROP_COLOR, GetWaveColor(wave));
      ObjectSetInteger(0, objName, OBJPROP_ANCHOR, anchor);
      ObjectSetInteger(0, objName, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, objName, OBJPROP_HIDDEN, false);  // Make visible in object list
      
      //--- Force chart redraw
      ChartRedraw(0);
   }
   else
   {
      Print("Failed to create object: ", objName, " Error: ", GetLastError());
   }
}

//+------------------------------------------------------------------+
//| Get wave name string                                              |
//+------------------------------------------------------------------+
string GetWaveName(ENUM_WAVE_STATE wave)
{
   switch(wave)
   {
      case WAVE_1: return "1";
      case WAVE_2: return "2";
      case WAVE_3: return "3";
      case WAVE_4: return "4";
      case WAVE_5: return "5";
      case WAVE_A: return "A";
      case WAVE_B: return "B";
      case WAVE_C: return "C";
      default:     return "";
   }
}

//+------------------------------------------------------------------+
//| Get color for each wave type                                      |
//+------------------------------------------------------------------+
color GetWaveColor(ENUM_WAVE_STATE wave)
{
   switch(wave)
   {
      case WAVE_1: return clrLime;        // Green - start of impulse
      case WAVE_2: return clrYellow;      // Yellow - correction
      case WAVE_3: return clrAqua;        // Cyan - strong impulse
      case WAVE_4: return clrOrange;      // Orange - correction
      case WAVE_5: return clrMagenta;     // Magenta - exhaustion
      case WAVE_A: return clrRed;         // Red - crash
      case WAVE_B: return clrCoral;       // Coral - bull trap
      case WAVE_C: return clrMaroon;      // Maroon - downfall
      default:     return InpLabelColor;
   }
}
//+------------------------------------------------------------------+
