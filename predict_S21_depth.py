import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
import joblib



# ==============================
# 选择测试网络
# ==============================

DEPTH=4


model=load_model(
    f"model/S21_depth{DEPTH}.keras"
)



# ==============================
# ADS数据
# ==============================

data=pd.read_csv(
    "data/microstrip_filter.csv"
)



L1_test=4.0
L2_test=4.0
Lstub_test=3.5



ads=data[
    (data["L1"]==L1_test)
    &
    (data["L2"]==L2_test)
    &
    (data["Lstub"]==Lstub_test)
]



freq=ads["freq"].values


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



S21_ads=ads["S21"].values




# ==============================
# 输入
# ==============================

X=[]


for f in freq_num:

    X.append(
        [
            L1_test,
            L2_test,
            Lstub_test,
            f
        ]
    )



X=np.array(X)



scaler_x=joblib.load(
    "model/scaler_x_depth.pkl"
)


scaler_y=joblib.load(
    "model/scaler_y_depth.pkl"
)



X=scaler_x.transform(
    X
)



# ==============================
# 预测
# ==============================

predict=model.predict(
    X
)



predict=scaler_y.inverse_transform(
    predict
)


predict=predict.flatten()



# ==============================
# 误差
# ==============================

error=np.abs(
    S21_ads-predict
)



print("===================")

print(
    "网络深度:",
    DEPTH
)


print(
    "平均误差(dB):",
    np.mean(error)
)


print(
    "最大误差(dB):",
    np.max(error)
)


print("===================")




# ==============================
# 曲线
# ==============================


plt.figure(
    figsize=(10,5)
)


plt.plot(
    freq_num,
    S21_ads,
    label="ADS"
)



plt.plot(
    freq_num,
    predict,
    "--",
    label=f"NN depth{DEPTH}"
)



plt.xlabel(
    "Frequency(GHz)"
)


plt.ylabel(
    "S21(dB)"
)


plt.legend()

plt.grid()



plt.savefig(
    f"S21_depth{DEPTH}_compare.png",
    dpi=300
)


print("完成")
