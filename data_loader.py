import tensorflow as tf
import os
import json
import pickle
import re
import config
from keras import layers

@tf.keras.utils.register_keras_serializable()
def custom_standardization(input_string):
    lowercased = tf.strings.lower(input_string)

    for token in config.SPECIAL_TOKENS:
        escaped_token = re.escape(token)
        lowercased = tf.strings.regex_replace(lowercased, escaped_token, f" {token} ")

    stripped = tf.strings.regex_replace(lowercased, "[^a-z0-9а-яё <|>]", "")

    return stripped

def data_generator():
    if not os.path.exists(config.FILE_PATH):
        raise FileNotFoundError(f"Файл {config.FILE_PATH} не найден!")

    with open(config.FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                msgs = obj.get("messages", [])

                text_parts = []
                for m in msgs:
                    role = m['role']
                    content = m['content']
                    if role == 'system':
                        text_parts.append(f"{config.SYS_TOKEN} {content}")
                    elif role == 'user':
                        text_parts.append(f"{config.USR_TOKEN} {content}")
                    elif role == 'assistant':
                        text_parts.append(f"{config.BOT_TOKEN} {content}")

                text_parts.append(config.BOT_TOKEN)

                full_text = " ".join(text_parts)
                yield full_text
            except:
                continue

def get_vectorizer(train_mode=True):
    if os.path.exists(config.VOCAB_PATH):
        print(f"Loading existing vocabulary from {config.VOCAB_PATH}...")
        try:
            with open(config.VOCAB_PATH, "rb") as f:
                vocab = pickle.load(f)

            vectorizer = layers.TextVectorization(
                vocabulary=vocab,
                output_mode="int",
                output_sequence_length=config.MAX_LEN + 1,
                standardize=custom_standardization,
                split="whitespace"
            )
            return vectorizer
        except Exception as e:
            print(f"Warning: Could not load vocab ({e}). Creating new one.")

    print("Creating new vectorizer...")
    vectorizer = layers.TextVectorization(
        max_tokens=config.VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=config.MAX_LEN + 1,
        standardize=custom_standardization,
        split="whitespace"
    )
    return vectorizer

def create_dataset(vectorizer):
    raw_ds = tf.data.Dataset.from_generator(
        data_generator,
        output_signature=tf.TensorSpec(shape=(), dtype=tf.string)
    )

    if vectorizer.vocabulary_size() < 50:
        print("Adapting tokenizer to data...")
        subset = raw_ds.take(5000).batch(128)
        vectorizer.adapt(subset)

        vocab = vectorizer.get_vocabulary()
        with open(config.VOCAB_PATH, "wb") as f:
            pickle.dump(vocab, f)
        print(f"Vocabulary saved! Size: {len(vocab)}")

    def process_text(text):
        tokens = vectorizer(text)
        return tokens[..., :-1], tokens[..., 1:]

    ds = raw_ds.map(process_text, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.cache()

    ds = ds.shuffle(buffer_size=5000)

    ds = ds.batch(config.BATCH_SIZE)

    ds = ds.repeat()

    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds
