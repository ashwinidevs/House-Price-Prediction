import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
df = pd.read_csv(r"dataset\Bengaluru_House_Data.csv")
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

area=input("enter area type : ")
user_location=input("enter location for which you want to predict price : ")
if user_location not in known_locations:
    user_location = "others"
size=int(input("enter the n umber of rooms : "))
total_sqft=float(input("enter sqft : "))
bath=int(input("enter number of bathrooms : "))

user_input={"area_type":[area],
            "location":[user_location],
            "size":[size],
            "total_sqft":[total_sqft],
            "bath":[bath]
            }
inputs=pd.DataFrame(user_input)

inputs=pd.get_dummies(inputs,columns=["area_type"])
inputs=pd.get_dummies(inputs,columns=["location"])
inputs=inputs.reindex(columns=X.columns,fill_value=0)
prediction=model.predict(inputs)[0]
print("Estimated house price:", round(prediction, 2), "Lakhs")