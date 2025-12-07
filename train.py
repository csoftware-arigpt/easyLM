import pickle
import os
import config
import model as model_lib
import data_loader

def count_lines(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def main():
    print(f"Training on device: {model_lib.tf.config.list_physical_devices()}")

    vectorizer = data_loader.get_vectorizer(train_mode=True)
    train_ds = data_loader.create_dataset(vectorizer)

    vocab = vectorizer.get_vocabulary()
    with open(config.VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    print(f"Vocabulary saved (Size: {len(vocab)})")

    total_samples = count_lines(config.FILE_PATH)
    steps_per_epoch = total_samples // config.BATCH_SIZE

    print(f"Total samples: {total_samples}")
    print(f"Steps per epoch: {steps_per_epoch}")

    model = model_lib.build_model()

    if steps_per_epoch == 0: steps_per_epoch = 1

    print("Starting training...")
    model.fit(train_ds, epochs=config.EPOCHS, steps_per_epoch=steps_per_epoch)

    model.save_weights(config.WEIGHTS_PATH)
    print(f"Weights saved to {config.WEIGHTS_PATH}")

if __name__ == "__main__":
    main()
