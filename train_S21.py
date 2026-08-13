import pandas as pd
import numpy as np


# ==========================
# 设置网络深度
# ==========================

DEPTH = 4
# 1: 128
# 2: 128-128
# 3: 256-128-64
# 4: 256-256-128-64



# ==========================
# 1.读取ADS数据
# ==========================

data=pd.read_csv(
    "data/microstrip_filter.csv"
)


print(data.shape)



# ==========================
# 2.频率处理
# ==========================

def freq_to_float(x):

    if isinstance(x,str):
        return float(
            x.replace(" GHz","")
        )

    else:
        return x



data["freq"]=data["freq"].apply(
    freq_to_float
)



# ==========================
# 3.输入输出
# ==========================

X=data[
    [
        "L1",
        "L2",
        "Lstub",
        "freq"
    ]
].values



Y=data[
    [
        "S21"
    ]
].values



print("输入:")
print(X.shape)

print("输出:")
print(Y.shape)




# ==========================
# 4.划分数据
# ==========================

from sklearn.model_selection import train_test_split


X_train,X_test,y_train,y_test=train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)




# ==========================
# 5.归一化
# ==========================

from sklearn.preprocessing import StandardScaler


scaler_x=StandardScaler()

scaler_y=StandardScaler()



X_train=scaler_x.fit_transform(
    X_train
)


X_test=scaler_x.transform(
    X_test
)



y_train=scaler_y.fit_transform(
    y_train
)


y_test=scaler_y.transform(
    y_test
)



import joblib


joblib.dump(
    scaler_x,
    "model/scaler_x_depth.pkl"
)


joblib.dump(
    scaler_y,
    "model/scaler_y_depth.pkl"
)




# ==========================
# 6.建立网络
# ==========================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Input



model=Sequential()


model.add(
    Input(shape=(4,))
)



# --------
# depth1
# --------

if DEPTH==1:

    model.add(
        Dense(
            128,
            activation="relu"
        )
    )



# --------
# depth2
# --------

elif DEPTH==2:

    model.add(
        Dense(
            128,
            activation="relu"
        )
    )

    model.add(
        Dense(
            128,
            activation="relu"
        )
    )



# --------
# depth3
# --------

elif DEPTH==3:

    model.add(
        Dense(
            256,
            activation="relu"
        )
    )

    model.add(
        Dense(
            128,
            activation="relu"
        )
    )

    model.add(
        Dense(
            64,
            activation="relu"
        )
    )



# --------
# depth4
# --------

elif DEPTH==4:


    model.add(
        Dense(
            256,
            activation="relu"
        )
    )


    model.add(
        Dense(
            256,
            activation="relu"
        )
    )


    model.add(
        Dense(
            128,
            activation="relu"
        )
    )


    model.add(
        Dense(
            64,
            activation="relu"
        )
    )



model.add(
    Dense(1)
)



model.summary()




# ==========================
# 7.训练
# ==========================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)



history=model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=256,
    validation_data=(
        X_test,
        y_test
    )
)




# ==========================
# 8.保存
# ==========================


model.save(
    f"model/S21_depth{DEPTH}.keras"
)


print("================")
print(
    f"S21_depth{DEPTH}模型保存完成"
)
print("================")




# ==========================
# 9.loss
# ==========================

import matplotlib.pyplot as plt


plt.figure(figsize=(8,5))


plt.plot(
    history.history["loss"],
    label="train"
)


plt.plot(
    history.history["val_loss"],
    label="validation"
)


plt.xlabel("Epoch")

plt.ylabel("MSE")


plt.legend()

plt.grid()


plt.savefig(
    f"S21_depth{DEPTH}_loss.png",
    dpi=300
)
