import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression

df = pd.read_csv("dataset/Bengaluru_House_Data.csv")
df=df.dropna(subset=["location","size"])
df["bath"]=df["bath"].fillna(df["bath"].median())
df=df.drop(columns=["society", "balcony","availability"])
df=df.drop_duplicates()
df["size"]=df["size"].str.extract(r'(\d+)').astype(int)
df=pd.get_dummies(df,columns=["area_type"],dtype="int")
loc_con=df["location"].value_counts()
rare=loc_con[loc_con<10].index
df["location"]=df["location"].replace(rare,"others")
known_locations = df["location"].unique()
df=pd.get_dummies(df,columns=["location"],dtype="int")
def convert(x):
    try:
        return float(x)
    except:
        if "-" in x:
            a,b=x.split("-")
            return (float(a)+float(b))/2
        return None
df["total_sqft"]=df["total_sqft"].apply(convert)
df=df.dropna(subset=["total_sqft"])


X=df.drop("price", axis=1)
y=df["price"]
model=LinearRegression()
xtrain,xtest,ytrain,ytest=train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(xtrain,ytrain)

ypred = model.predict(xtest)
mae = mean_absolute_error(ytest, ypred)
mse = mean_squared_error(ytest, ypred)
rmse = mse ** 0.5
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

joblib.dump({
    "model": model,
    "columns": X.columns.tolist(),
    "known_locations": known_locations.tolist()
}, "house_price_model.pkl")