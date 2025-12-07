# chat.py
import numpy as np
import tensorflow as tf
import config
import model as model_lib
import data_loader

class ChatBot:
    def __init__(self):
        print("Loading vectorizer...")
        self.vectorizer = data_loader.get_vectorizer(train_mode=False)
        self.vocab = self.vectorizer.get_vocabulary()
        self.idx_to_word = {i: w for i, w in enumerate(self.vocab)}

        try:
            self.sys_idx = self.vocab.index(config.SYS_TOKEN.lower())
            self.usr_idx = self.vocab.index(config.USR_TOKEN.lower())
            self.bot_idx = self.vocab.index(config.BOT_TOKEN.lower())
        except ValueError:
            print("WARNING: Special tokens not found in vocabulary! Model may not be properly trained.")
            self.sys_idx = self.usr_idx = self.bot_idx = -1

        self.stop_token_ids = {self.sys_idx, self.usr_idx, self.bot_idx}

        print("Building model...")
        self.model = model_lib.build_model()
        try:
            self.model.load_weights(config.WEIGHTS_PATH)
            print("Weights loaded.")
        except:
            print("Weights NOT found. Random initialization.")

    def generate(self, messages, temperature=0.5, max_new_tokens=100):
        prompt = ""
        for m in messages:
            r, c = m['role'], m['content']
            if r == 'system': prompt += f"{config.SYS_TOKEN} {c} "
            elif r == 'user': prompt += f"{config.USR_TOKEN} {c} "
            elif r == 'assistant': prompt += f"{config.BOT_TOKEN} {c} "

        prompt += f"{config.BOT_TOKEN} "

        token_ids = list(self.vectorizer([prompt]).numpy()[0])
        token_ids = [t for t in token_ids if t != 0]

        generated_tokens = []

        for i in range(max_new_tokens):
            input_seq = token_ids[-config.MAX_LEN:]
            pad_len = config.MAX_LEN - len(input_seq)
            input_tensor = np.pad(input_seq, (pad_len, 0), 'constant')
            input_tensor = np.expand_dims(input_tensor, 0)

            preds = self.model.predict(input_tensor, verbose=0)[0, -1, :]

            preds[0] = -float('inf')
            preds[1] = -float('inf')

            preds = np.array(preds).astype("float64")
            preds = preds / temperature
            exp_preds = np.exp(preds - np.max(preds))
            probs = exp_preds / np.sum(exp_preds)

            next_token_idx = np.random.choice(len(probs), p=probs)

            if next_token_idx in self.stop_token_ids:
                break

            token_ids.append(next_token_idx)
            generated_tokens.append(next_token_idx)

        output_text = []
        for idx in generated_tokens:
            word = self.idx_to_word.get(idx, "")
            output_text.append(word)

        return " ".join(output_text)

if __name__ == "__main__":
    bot = ChatBot()
    history = [{"role": "system", "content": "You are a smart assistant."}]

    print("\n--- Chat ready. Type 'q' to exit ---")
    while True:
        q = input("\nYou: ")
        if q.lower() == 'q': break

        history.append({"role": "user", "content": q})
        res = bot.generate(history)
        print(f"Bot: {res}")
        history.append({"role": "assistant", "content": res})
