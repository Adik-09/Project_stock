from django.shortcuts import render,redirect
import yfinance as yf
from django.core.cache import cache
import matplotlib.pyplot as plt
import base64
import io
from django.http import JsonResponse
from .ml.stock_predictor import predict_stock
from .utils import get_summary

def get_stock_data(ticker, period="2y", interval="1d"):
    data = cache.get(f'stock_data_{ticker}')
    if data is None:
        tic_data = yf.Ticker(ticker)
        data = tic_data.history(period=period, interval=interval, actions=False)  
        # keep DateTimeIndex for resampling
        if 'Volume' in data.columns:
            data.drop(columns='Volume', inplace=True)
        cache.set(f'stock_data_{ticker}', data, 300)  # cache for 5 mins
    return data

def home(request):
    
    if request.method=='POST':
        tic = request.POST.get('stock_tic')
        return redirect('stock_predict',ticker=tic)
    
    tickers = {
        "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google", "AMZN": "Amazon",
        "META": "Meta", "TSLA": "Tesla", "NVDA": "Nvidia", "NFLX": "Netflix",
        "WBD": "Warner Bros. Discovery, Inc", "ADBE": "Adobe Inc"
    }
    
    data_dict = []

    for key, name in tickers.items():
        data = get_stock_data(key)
        closing_price = data['Close'].iloc[-1]
        prev_close = data['Close'].iloc[-2]
        change_percent = ((closing_price - prev_close) / prev_close) * 100

        stock_info = {
            'Company_name': name,
            'ticker': key,
            'closing_price': round(closing_price, 2),
            'change_percent': round(change_percent, 2)
        }
        data_dict.append(stock_info)

    # Sort by daily % change
    data_dict.sort(key=lambda x: x['change_percent'], reverse=True)
    top_gainer = data_dict[:3]
    top_losser = data_dict[-3:]

    return render(request, 'stock.html', {
        'data_dict': data_dict,
        'top_gainer': top_gainer,
        'top_losser': top_losser
    })

def chart(request, ticker):
    plt.switch_backend('AGG')  # server-safe backend
    data = get_stock_data(ticker)
    data_sum = data.tail(20)   

    # Always resample after fetching data
    monthly_data = data['Close'].resample('ME').last()

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(monthly_data.index, monthly_data.values, marker='.')
    plt.title(f"{ticker} Monthly Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close()
    
    
    prompt = f"Give me the summary of the given context : {data_sum.to_string()}"
    summary = get_summary(prompt)

    return render(request, "chart.html", {"chart": image_base64,'summary':summary})

def stock_predict_view(request, ticker):
    try:
        result = predict_stock(ticker)
        return render(request,'predict.html',result)
    except Exception as e:
        return JsonResponse({"error": str(e)})