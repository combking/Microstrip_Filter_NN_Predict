import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

import joblib



# ==============================
# 1.读取ADS数据
# ==============================

data=pd.read_csv(
    "data/microstrip_filter.csv"
)



# ==============================
# 2.选择测试结构
# ==============================

L1_test=4.0
L2_test=4.0
Lstub_test=3.5



ads_data=data[
    (data["L1"]==L1_test)
    &
    (data["L2"]==L2_test)
    &
    (data["Lstub"]==Lstub_test)
]



freq=ads_data["freq"].values



freq_num=[]


for f in freq:

    if isinstance(f,str):

        freq_num.append(
            float(
                f.replace(" GHz","")
            )
        )

    else:

        freq_num.append(f)



freq_num=np.array(freq_num)



S21_ads=ads_data["S21"].values

S11_ads=ads_data["S11"].values



print(
    "ADS点数:",
    len(S21_ads)
)



# ==============================
# 3.加载模型
# ==============================


model_S21=load_model(
    "model/S21_model.keras"
)


model_S11=load_model(
    "model/S11_model.keras"
)



# ==============================
# 4.加载scaler
# ==============================


scaler_x_S21=joblib.load(
    "model/scaler_x_S21.pkl"
)


scaler_y_S21=joblib.load(
    "model/scaler_y_S21.pkl"
)



scaler_x_S11=joblib.load(
    "model/scaler_x_S11.pkl"
)


scaler_y_S11=joblib.load(
    "model/scaler_y_S11.pkl"
)



# ==============================
# 5.输入
# ==============================


X_predict=[]


for f in freq_num:

    X_predict.append(
        [
            L1_test,
            L2_test,
            Lstub_test,
            f
        ]
    )


X_predict=np.array(
    X_predict
)



# ==============================
# 6.S21预测
# ==============================


X1=scaler_x_S21.transform(
    X_predict
)



S21_predict=model_S21.predict(
    X1
)



S21_predict=scaler_y_S21.inverse_transform(
    S21_predict
)



S21_predict=S21_predict.flatten()



# ==============================
# 7.S11预测
# ==============================


X2=scaler_x_S11.transform(
    X_predict
)



S11_predict=model_S11.predict(
    X2
)



S11_predict=scaler_y_S11.inverse_transform(
    S11_predict
)



S11_predict=S11_predict.flatten()



print(
    "预测点:",
    len(S21_predict)
)



# ==============================
# 8.误差
# ==============================


error_S21=np.abs(
    S21_ads-S21_predict
)



error_S11=np.abs(
    S11_ads-S11_predict
)



print("===================")


print(
    "S21平均误差(dB):",
    np.mean(error_S21)
)


print(
    "S21最大误差(dB):",
    np.max(error_S21)
)



print("-------------------")



print(
    "S11平均误差(dB):",
    np.mean(error_S11)
)


print(
    "S11最大误差(dB):",
    np.max(error_S11)
)



print("===================")



# ==============================
# 9.绘图
# ==============================


plt.figure(figsize=(10,5))


plt.plot(
    freq_num,
    S21_ads,
    label="ADS S21"
)


plt.plot(
    freq_num,
    S21_predict,
    "--",
    label="NN S21"
)


plt.xlabel("Frequency(GHz)")

plt.ylabel("S21(dB)")


plt.legend()

plt.grid()


plt.savefig(
    "S21_compare.png",
    dpi=300
)





plt.figure(figsize=(10,5))


plt.plot(
    freq_num,
    S11_ads,
    label="ADS S11"
)


plt.plot(
    freq_num,
    S11_predict,
    "--",
    label="NN S11"
)



plt.xlabel("Frequency(GHz)")

plt.ylabel("S11(dB)")


plt.legend()

plt.grid()


plt.savefig(
    "S11_compare.png",
    dpi=300
)



print("===================")
print("预测完成")
print("===================")