from django.urls import path
from .views import *

urlpatterns = [
    path('stock_home/',home),
    path('stock_chart/<str:ticker>/',chart),
    path("predict/<str:ticker>/", stock_predict_view, name="stock_predict"),
]
