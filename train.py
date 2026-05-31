from sklearn.tree import DecisionTreeRegressor
from misc import load_data, split_data, preprocess_features, train_model, evaluate_model


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # Decision Tree does not require scaling
    X_train, X_test = preprocess_features(X_train, X_test, scale=False)

    model = DecisionTreeRegressor(random_state=42)
    model = train_model(model, X_train, y_train)

    mse = evaluate_model(model, X_test, y_test)
    print(f"DecisionTreeRegressor Test MSE: {mse:.4f}")


if __name__ == "__main__":
    main()