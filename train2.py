from sklearn.kernel_ridge import KernelRidge
from misc import load_data, split_data, preprocess_features, train_model, evaluate_model


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # Kernel Ridge works better with scaled features
    X_train, X_test = preprocess_features(X_train, X_test, scale=True)

    model = KernelRidge(alpha=1.0, kernel="rbf")
    model = train_model(model, X_train, y_train)

    mse = evaluate_model(model, X_test, y_test)
    print(f"KernelRidge Test MSE: {mse:.4f}")


if __name__ == "__main__":
    main()