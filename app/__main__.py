from app import create_app

app = create_app()

if __name__ == "__main__":
    MODEL_PATHS = app.config["MODEL_PATHS"]
    print("Scanning models...")
    if MODEL_PATHS:
        print(f"Found {len(MODEL_PATHS)} models.")
    else:
        print("No saved models found. Please check the saved_models folder.")
    app.run(debug=True)
