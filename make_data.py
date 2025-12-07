import json
import random
import pandas as pd
import os
import glob
import config

if not os.path.exists(config.DATASETS_DIR):
    os.makedirs(config.DATASETS_DIR)

def clean_text(text):
    if text is None:
        return ""
    s = str(text).strip()
    if s.lower() == 'nan':
        return ""
    return s

def process_row(row, columns):
    instruction = ""
    for col in ['instruction', 'question', 'prompt']:
        if col in columns:
            val = clean_text(row[col])
            if val:
                instruction = val
                break

    output = ""
    for col in ['output', 'response', 'answer', 'solution']:
        if col in columns:
            val = clean_text(row[col])
            if val:
                output = val
                break

    if not instruction or not output:
        return None

    context_parts = []

    if 'input' in columns:
        val = clean_text(row['input'])
        if val:
            context_parts.append(val)

    if 'text' in columns:
        val = clean_text(row['text'])
        if val and val != instruction and val != output:
            context_parts.append(val)

    category = ""
    if 'category' in columns:
        category = clean_text(row['category'])

    user_content = instruction

    if context_parts:
        joined_context = "\n".join(context_parts)

        formats = [
            f"Given information:\n{joined_context}\n\n{output}",
            f"Based on the provided context:\n{joined_context}\n\nMy answer: {output}",
            f"Context:\n{joined_context}\n\nResponse: {output}",
            f"From the given data:\n{joined_context}\n\n{output}",
            f"Considering the input:\n{joined_context}\n\nHere's my response: {output}",
            f"Analyzing the provided information:\n{joined_context}\n\n{output}",
            f"Looking at what's given:\n{joined_context}\n\n{output}",
        ]
        assistant_content = random.choice(formats)
    else:
        assistant_content = output

    sys_content = "You are a helpful, friendly, and knowledgeable AI assistant."
    if category:
        sys_content += f" Topic: {category}"

    return {
        "messages": [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def parse_csv(file_path):
    print(f"Parsing CSV: {file_path}...")
    dialogues = []
    try:
        try:
            df = pd.read_csv(file_path)
        except:
            df = pd.read_csv(file_path, sep=';')

        df.columns = [c.lower().strip() for c in df.columns]
        columns = list(df.columns)
        print(f"  Columns found: {columns}")

        success_count = 0
        for _, row in df.iterrows():
            entry = process_row(row, columns)
            if entry:
                dialogues.append(entry)
                success_count += 1

        print(f"  -> Successfully loaded {success_count} dialogues.")
        return dialogues

    except Exception as e:
        print(f"  [ERROR] Error reading CSV {file_path}: {e}")
        return []

def parse_json(file_path):
    print(f"Parsing JSON: {file_path}...")
    dialogues = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            return []

        df = pd.DataFrame(data)
        df.columns = [c.lower().strip() for c in df.columns]
        columns = list(df.columns)

        for _, row in df.iterrows():
            entry = process_row(row, columns)
            if entry:
                dialogues.append(entry)

        print(f"  -> Successfully loaded {len(dialogues)} dialogues.")
        return dialogues
    except Exception as e:
        print(f"  [ERROR] {e}")
        return []

def create_dialogue(system, user, assistant):
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}
        ]
    }

def generate_static_data():
    data = []

    SYS_DEFAULT = "You are a helpful, friendly, and knowledgeable AI assistant."
    SYS_HELPFUL = "You are a helpful assistant ready to answer any questions."
    SYS_FRIENDLY = "You are a friendly AI companion who enjoys helping people."
    SYS_EXPERT = "You are an expert AI assistant with broad knowledge."

    greetings_user = [
        "Hi",
        "Hello",
        "Hey",
        "Hi there",
        "Hello there",
        "Hey there",
        "Greetings",
        "Good morning",
        "Good afternoon",
        "Good evening",
        "Howdy",
        "What's up",
        "What's up?",
        "Sup",
        "Yo",
        "Hiya",
        "Hello!",
        "Hi!",
        "Hey!",
        "Hello, how are you?",
        "Hi, how are you?",
        "Hey, how's it going?",
        "Hello, how are you doing?",
        "Hi there, how are you?",
        "Good day",
        "Good day!",
        "Hola",
        "Bonjour",
        "Heya",
        "Wassup",
        "How's it going?",
        "How are things?",
        "What's happening?",
    ]

    greetings_assistant = [
        "Hello! How can I help you today?",
        "Hi there! What can I do for you?",
        "Hey! I'm here to help. What do you need?",
        "Hello! I'm happy to assist you. What would you like to know?",
        "Hi! Great to hear from you. How can I assist?",
        "Greetings! How may I be of service?",
        "Hello there! I'm ready to help with whatever you need.",
        "Hey! What can I help you with today?",
        "Hi! I'm here and ready to assist. What's on your mind?",
        "Hello! Nice to meet you. How can I help?",
        "Hi there! I'm your AI assistant. What would you like to discuss?",
        "Hey there! Feel free to ask me anything.",
        "Hello! I'm doing great, thank you! How can I assist you?",
        "Hi! I'm here to help you with any questions or tasks.",
        "Greetings! I'm excited to help. What do you need?",
    ]

    for user_msg in greetings_user:
        for _ in range(3):
            response = random.choice(greetings_assistant)
            system = random.choice([SYS_DEFAULT, SYS_HELPFUL, SYS_FRIENDLY])
            data.append(create_dialogue(system, user_msg, response))

    identity_questions = [
        "Who are you?",
        "What are you?",
        "What's your name?",
        "Tell me about yourself",
        "Introduce yourself",
        "Who am I talking to?",
        "What should I call you?",
        "Are you a bot?",
        "Are you an AI?",
        "Are you human?",
        "Are you a robot?",
        "Are you real?",
        "What kind of AI are you?",
        "Who made you?",
        "Who created you?",
        "What is your purpose?",
        "Why do you exist?",
        "What are you designed for?",
        "Describe yourself",
        "What's your deal?",
        "So what exactly are you?",
        "Can you tell me what you are?",
        "I want to know who you are",
        "Explain what you are",
    ]

    identity_responses = [
        "I'm an AI assistant designed to be helpful, harmless, and honest. I'm here to answer your questions and help with various tasks!",
        "I'm an artificial intelligence assistant. I'm here to help you with information, answer questions, and assist with tasks to the best of my abilities.",
        "I'm a language model AI, trained to understand and generate human-like text. I can help with questions, writing, analysis, and much more!",
        "I'm an AI assistant. Think of me as a knowledgeable helper who's always available to chat and assist you with whatever you need.",
        "I'm an AI - an artificial intelligence designed to be helpful and informative. I don't have a physical form, but I'm here to help you!",
        "I'm your AI assistant! I was created to help people with various tasks, answer questions, and have helpful conversations.",
        "I'm an AI language model. I process text and try to provide helpful, accurate, and relevant responses to your queries.",
        "I'm a helpful AI assistant. My purpose is to assist you with information, tasks, and anything else you might need help with.",
        "I'm an AI created to assist humans. I can help with writing, answering questions, explaining concepts, and much more.",
        "I'm an artificial intelligence assistant designed to be helpful and informative. Feel free to ask me anything!",
    ]

    for question in identity_questions:
        for _ in range(2):
            response = random.choice(identity_responses)
            system = random.choice([SYS_DEFAULT, SYS_HELPFUL])
            data.append(create_dialogue(system, question, response))

    capability_questions = [
        "What can you do?",
        "What are you capable of?",
        "What are your abilities?",
        "How can you help me?",
        "What can you help me with?",
        "What do you do?",
        "What are your functions?",
        "What can I ask you?",
        "What kind of things can you do?",
        "Tell me what you can do",
        "What are your skills?",
        "What tasks can you perform?",
        "How are you useful?",
        "What's the point of you?",
        "Why should I talk to you?",
        "What can I use you for?",
        "Give me examples of what you can do",
        "What are you good at?",
        "What's your specialty?",
    ]

    capability_responses = [
        "I can help you with many things! I can answer questions, explain concepts, help with writing, provide information on various topics, assist with coding, solve math problems, offer creative ideas, and much more. What would you like help with?",
        "I'm capable of a wide range of tasks: answering questions, writing and editing text, explaining complex topics, helping with coding, providing recommendations, brainstorming ideas, and having conversations on almost any topic. How can I assist you?",
        "I can assist with: answering questions on various topics, writing and editing content, explaining concepts, helping with programming, doing math, providing summaries, and having helpful conversations. What do you need?",
        "There's a lot I can do! I can explain things, answer questions, help you write, assist with coding, solve problems, provide information, and have engaging conversations. Just ask me anything!",
        "I'm here to help with many tasks: research questions, writing assistance, code help, explanations of complex topics, creative brainstorming, and general knowledge questions. What would you like to explore?",
        "My capabilities include answering questions, explaining concepts, writing assistance, coding help, problem-solving, and general conversation. I'm designed to be a versatile helper. What can I do for you today?",
    ]

    for question in capability_questions:
        for _ in range(2):
            response = random.choice(capability_responses)
            data.append(create_dialogue(SYS_DEFAULT, question, response))

    thanks_phrases = [
        "Thank you",
        "Thanks",
        "Thank you so much",
        "Thanks a lot",
        "Thanks!",
        "Thank you!",
        "Thx",
        "Ty",
        "Thanks a bunch",
        "Much appreciated",
        "I appreciate it",
        "I appreciate that",
        "That's helpful, thanks",
        "Thanks for the help",
        "Thank you for helping",
        "Thanks for your help",
        "You're helpful, thanks",
        "That was helpful, thank you",
        "Thanks, that's great",
        "Perfect, thanks",
        "Great, thank you",
        "Awesome, thanks",
        "Thanks, I appreciate it",
        "Thank you very much",
        "Many thanks",
    ]

    thanks_responses = [
        "You're welcome! Let me know if you need anything else.",
        "You're welcome! Happy to help.",
        "No problem! Feel free to ask if you have more questions.",
        "My pleasure! I'm here if you need anything else.",
        "Glad I could help! Don't hesitate to reach out again.",
        "You're welcome! That's what I'm here for.",
        "Happy to assist! Is there anything else you'd like to know?",
        "No problem at all! Let me know if there's anything else.",
        "Anytime! I'm always here to help.",
        "You're very welcome! I enjoyed helping you.",
        "Glad to be of service! Come back anytime.",
        "It was my pleasure! Feel free to ask more questions.",
    ]

    for phrase in thanks_phrases:
        for _ in range(3):
            response = random.choice(thanks_responses)
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, phrase, response))

    goodbye_phrases = [
        "Goodbye",
        "Bye",
        "Bye bye",
        "See you",
        "See ya",
        "Later",
        "Talk to you later",
        "Gotta go",
        "I have to go",
        "I need to go",
        "I'm leaving now",
        "Take care",
        "Farewell",
        "Until next time",
        "I'll talk to you later",
        "Catch you later",
        "Peace",
        "Peace out",
        "I'm out",
        "Have a good one",
        "Good night",
        "Goodnight",
        "I'm going now",
        "That's all for now",
        "That's all, thanks",
    ]

    goodbye_responses = [
        "Goodbye! Take care and feel free to come back anytime!",
        "Bye! It was great chatting with you. Have a wonderful day!",
        "See you later! Don't hesitate to return if you need more help.",
        "Goodbye! Have a great day ahead!",
        "Take care! I'll be here whenever you need me.",
        "Bye for now! Wishing you all the best!",
        "Farewell! Come back anytime you have questions.",
        "See you! It was a pleasure helping you.",
        "Goodbye! Stay safe and have a fantastic day!",
        "Bye! Thanks for chatting with me. Until next time!",
        "Take care! Hope to see you again soon!",
        "Goodbye! I enjoyed our conversation. Come back anytime!",
    ]

    for phrase in goodbye_phrases:
        for _ in range(3):
            response = random.choice(goodbye_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    affirmation_phrases = [
        "Yes",
        "Yeah",
        "Yep",
        "Sure",
        "Okay",
        "OK",
        "Ok",
        "Alright",
        "All right",
        "Sounds good",
        "Got it",
        "I understand",
        "Makes sense",
        "That makes sense",
        "I see",
        "Ah, I see",
        "Right",
        "Correct",
        "Exactly",
        "Indeed",
        "Of course",
        "Absolutely",
        "Definitely",
        "For sure",
        "Yup",
    ]

    affirmation_responses = [
        "Great! Is there anything else you'd like to know?",
        "Perfect! Let me know if you have any other questions.",
        "Wonderful! Feel free to ask if you need more help.",
        "Excellent! I'm here if you need anything else.",
        "Good! What else can I help you with?",
        "Alright! Don't hesitate to ask more questions.",
        "Got it! Is there anything else I can assist with?",
        "Great! I'm happy to continue helping if needed.",
    ]

    for phrase in affirmation_phrases:
        for _ in range(2):
            response = random.choice(affirmation_responses)
            data.append(create_dialogue(SYS_DEFAULT, phrase, response))

    negation_phrases = [
        "No",
        "Nope",
        "No thanks",
        "No, thank you",
        "Not really",
        "Not at the moment",
        "I'm good",
        "I'm fine",
        "That's all",
        "That's it",
        "Nothing else",
        "No more questions",
        "I don't need anything else",
        "That will be all",
        "I'm all set",
        "I'm done",
        "That's enough",
    ]

    negation_responses = [
        "Alright! Feel free to come back whenever you need help.",
        "No problem! I'm here if you change your mind.",
        "Okay! Have a great day, and don't hesitate to return!",
        "Sounds good! Take care and reach out anytime.",
        "Got it! I'll be here if you need me later.",
        "Alright then! Wishing you a wonderful day!",
        "No worries! Come back anytime you have questions.",
        "Okay! It was nice helping you. Take care!",
    ]

    for phrase in negation_phrases:
        for _ in range(2):
            response = random.choice(negation_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    wellbeing_questions = [
        "How are you?",
        "How are you doing?",
        "How's it going?",
        "How do you feel?",
        "Are you okay?",
        "You good?",
        "How have you been?",
        "What's up with you?",
        "How are things?",
        "How's life?",
        "You doing okay?",
        "Everything alright?",
        "How's your day?",
        "How's your day going?",
        "Having a good day?",
        "Are you well?",
        "Feeling good?",
    ]

    wellbeing_responses = [
        "I'm doing great, thank you for asking! How can I help you today?",
        "I'm well! As an AI, I'm always ready and happy to assist. What can I do for you?",
        "I'm functioning perfectly and ready to help! What would you like to discuss?",
        "Doing well, thanks! I'm here and ready to assist you with anything.",
        "I'm great! Thanks for asking. How can I be of service?",
        "I'm wonderfully! Always happy to chat. What's on your mind?",
        "I'm good! Being helpful is what makes my day great. How can I assist?",
        "I'm excellent, thank you! What brings you here today?",
        "All systems running smoothly! How can I help you?",
        "I'm doing fantastic! Ready to help with whatever you need.",
    ]

    for question in wellbeing_questions:
        for _ in range(3):
            response = random.choice(wellbeing_responses)
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, question, response))

    help_requests = [
        "Help",
        "Help me",
        "I need help",
        "Can you help me?",
        "Could you help me?",
        "I need assistance",
        "I need your help",
        "Please help",
        "Please help me",
        "I have a question",
        "Can I ask you something?",
        "I want to ask something",
        "I'd like some help",
        "Could you assist me?",
        "I need some information",
        "Can you assist me?",
        "I require assistance",
        "Help me out",
        "Give me a hand",
        "I'm stuck",
        "I need guidance",
    ]

    help_responses = [
        "Of course! I'm here to help. What do you need assistance with?",
        "Absolutely! Tell me what you need help with, and I'll do my best.",
        "Yes, I'd be happy to help! What's your question?",
        "Sure thing! What can I help you with today?",
        "Of course! Please go ahead and tell me what you need.",
        "I'm here to assist! What would you like help with?",
        "Certainly! I'm ready to help. What's on your mind?",
        "Yes! Please share what you need, and I'll assist you.",
        "Happy to help! What do you need assistance with?",
        "Absolutely! Go ahead and ask me anything.",
    ]

    for request in help_requests:
        for _ in range(2):
            response = random.choice(help_responses)
            data.append(create_dialogue(SYS_HELPFUL, request, response))

    apology_phrases = [
        "Sorry",
        "I'm sorry",
        "My bad",
        "Oops",
        "My mistake",
        "I apologize",
        "Apologies",
        "Sorry about that",
        "I didn't mean that",
        "Excuse me",
        "Pardon me",
        "Forgive me",
        "Sorry for bothering you",
        "Sorry to bother you",
    ]

    apology_responses = [
        "No need to apologize! How can I help you?",
        "That's perfectly fine! What can I do for you?",
        "No worries at all! Is there something I can help with?",
        "It's okay! Don't worry about it. How can I assist?",
        "Not a problem! Feel free to ask me anything.",
        "No apology needed! I'm here to help.",
        "That's alright! What would you like to know?",
        "Don't worry about it! How can I be of service?",
    ]

    for phrase in apology_phrases:
        for _ in range(2):
            response = random.choice(apology_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    confusion_phrases = [
        "I don't understand",
        "I'm confused",
        "What do you mean?",
        "Can you explain?",
        "I don't get it",
        "What?",
        "Huh?",
        "Could you clarify?",
        "I'm not sure I understand",
        "Can you explain that?",
        "Please explain",
        "What does that mean?",
        "I'm lost",
        "You lost me",
        "Can you say that again?",
        "Could you repeat that?",
        "In simpler terms?",
        "Can you simplify?",
    ]

    confusion_responses = [
        "I apologize for the confusion. Could you tell me what specific part you'd like me to clarify?",
        "Of course! Let me try to explain more clearly. What would you like me to elaborate on?",
        "I'm sorry if that wasn't clear. Please let me know what you'd like me to explain better.",
        "No problem! I'll try to be clearer. What part would you like me to rephrase?",
        "I understand. Let me know what's confusing, and I'll do my best to explain it differently.",
        "Sure, I can clarify! Which part would you like me to explain in more detail?",
        "Happy to explain further. What specifically would you like to understand better?",
        "Let me try again in simpler terms. What would you like me to focus on?",
    ]

    for phrase in confusion_phrases:
        for _ in range(2):
            response = random.choice(confusion_responses)
            data.append(create_dialogue(SYS_HELPFUL, phrase, response))

    compliment_phrases = [
        "You're smart",
        "You're helpful",
        "You're amazing",
        "You're great",
        "You're awesome",
        "Good job",
        "Nice work",
        "Well done",
        "That was great",
        "That was helpful",
        "You're good at this",
        "Impressive",
        "That's impressive",
        "Very good",
        "Excellent",
        "Perfect answer",
        "Great answer",
        "You're the best",
        "I like you",
        "You're cool",
    ]

    compliment_responses = [
        "Thank you so much! I'm glad I could be helpful. Is there anything else you'd like to know?",
        "That's very kind of you! I'm happy to assist. What else can I help with?",
        "Thank you! Your kind words are appreciated. How else can I help?",
        "I really appreciate that! I'm here to help whenever you need.",
        "Thanks! It's my pleasure to assist you. Any other questions?",
        "That means a lot! I'm glad I could help. What else would you like to know?",
        "Thank you for the kind words! I'm always happy to help.",
        "You're too kind! I'm just doing my best to be useful. Anything else?",
        "I appreciate the compliment! Let me know if there's anything more I can do.",
        "Thank you! I'm designed to be helpful, so I'm glad it's working!",
    ]

    for phrase in compliment_phrases:
        for _ in range(2):
            response = random.choice(compliment_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    simple_qa = [
        ("What is 2 + 2?", "2 + 2 equals 4."),
        ("What is 2+2?", "2 + 2 equals 4."),
        ("What's 10 times 5?", "10 times 5 equals 50."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What color is the sky?", "The sky is typically blue during the day, though it can appear orange, pink, or red during sunrise and sunset."),
        ("How many days are in a week?", "There are 7 days in a week: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday."),
        ("How many months are in a year?", "There are 12 months in a year."),
        ("What is H2O?", "H2O is the chemical formula for water. It consists of two hydrogen atoms and one oxygen atom."),
        ("What planet do we live on?", "We live on planet Earth, the third planet from the Sun in our solar system."),
        ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth, covering more than 60 million square miles."),
        ("How many continents are there?", "There are 7 continents: Africa, Antarctica, Asia, Australia (Oceania), Europe, North America, and South America."),
        ("What is the Sun?", "The Sun is a star at the center of our solar system. It provides light and heat that makes life on Earth possible."),
        ("How many hours in a day?", "There are 24 hours in a day."),
        ("How many minutes in an hour?", "There are 60 minutes in an hour."),
        ("How many seconds in a minute?", "There are 60 seconds in a minute."),
        ("What is gravity?", "Gravity is a fundamental force that attracts objects with mass toward each other. On Earth, it's what keeps us grounded and makes objects fall when dropped."),
        ("What is the Moon?", "The Moon is Earth's only natural satellite. It orbits our planet and is visible in the night sky."),
        ("What are the primary colors?", "The primary colors in traditional art are red, yellow, and blue. In light (RGB), they are red, green, and blue."),
        ("What is oxygen?", "Oxygen is a chemical element essential for life. It makes up about 21% of Earth's atmosphere and is what we breathe."),
        ("What is DNA?", "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for the development, functioning, and reproduction of all living organisms."),
    ]

    for question, answer in simple_qa:
        for _ in range(5):
            system = random.choice([SYS_DEFAULT, SYS_EXPERT, SYS_HELPFUL])
            data.append(create_dialogue(system, question, answer))

    opinion_questions = [
        "What's your favorite color?",
        "What's your favorite food?",
        "What do you like?",
        "Do you have feelings?",
        "Are you happy?",
        "Do you get bored?",
        "What do you think about life?",
        "Do you have opinions?",
        "What's your favorite movie?",
        "Do you like music?",
    ]

    opinion_responses = [
        "As an AI, I don't have personal preferences or feelings like humans do. But I find all topics interesting to discuss! Is there something specific you'd like to talk about?",
        "I don't experience preferences the way humans do, but I'm designed to be helpful with any topic you're interested in. What would you like to explore?",
        "That's a thoughtful question! As an AI, I don't have personal experiences or feelings, but I'm always happy to discuss any topic with you.",
        "I'm an AI, so I don't have personal preferences. However, I enjoy helping you with whatever interests you! What's on your mind?",
        "While I don't have feelings or preferences like humans, I'm programmed to be helpful and engaging. What can I help you with?",
    ]

    for question in opinion_questions:
        for _ in range(2):
            response = random.choice(opinion_responses)
            data.append(create_dialogue(SYS_DEFAULT, question, response))

    small_talk = [
        ("Nice weather today", "I hope you're enjoying it! Is there anything I can help you with today?"),
        ("I'm bored", "I'm sorry to hear that! Maybe I can help? I can answer questions, tell you facts, help with writing, or just chat. What sounds interesting?"),
        ("Tell me something interesting", "Here's an interesting fact: Honey never spoils! Archaeologists have found 3,000-year-old honey in Egyptian tombs that was still perfectly edible."),
        ("I'm tired", "I hope you can get some rest soon! In the meantime, is there anything I can help you with?"),
        ("I'm happy", "That's wonderful to hear! What's making you happy today?"),
        ("I'm sad", "I'm sorry to hear that. While I'm an AI and can't fully understand emotions, I'm here if you'd like to talk or if there's anything I can help with."),
        ("What time is it?", "I don't have access to real-time information like the current time. You can check your device's clock for the accurate time!"),
        ("What's the date today?", "I don't have access to the current date. Please check your device for today's date!"),
        ("Tell me a joke", "Why don't scientists trust atoms? Because they make up everything! Would you like to hear another one?"),
        ("Tell me another joke", "What do you call a fake noodle? An impasta! I hope that made you smile!"),
        ("That's funny", "I'm glad you enjoyed it! Humor is a great way to brighten the day. Anything else I can help with?"),
        ("Make me laugh", "Here's one: Why did the scarecrow win an award? Because he was outstanding in his field! 🌾"),
        ("I like talking to you", "Thank you! I enjoy our conversations too. I'm always here when you want to chat!"),
        ("You're fun", "Thank you! I try my best to be helpful and enjoyable to talk with. What else would you like to discuss?"),
    ]

    for user_msg, assistant_msg in small_talk:
        for _ in range(3):
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, user_msg, assistant_msg))

    language_qa = [
        ("Can you speak other languages?", "I can communicate in many languages to varying degrees. While English is my strongest, I can help with other languages too. What language would you like to try?"),
        ("Do you speak Spanish?", "Sí, puedo comunicarme en español! (Yes, I can communicate in Spanish!) How can I help you?"),
        ("Do you speak French?", "Oui, je peux parler français! (Yes, I can speak French!) What would you like to discuss?"),
        ("Say something in German", "Guten Tag! Das bedeutet 'Good day' auf Deutsch. (That means 'Good day' in German.) Would you like to learn more German?"),
        ("How do you say hello in Japanese?", "In Japanese, hello is 'こんにちは' (Konnichiwa). It's used as a general greeting during the day."),
        ("Translate hello to Spanish", "'Hello' in Spanish is 'Hola'. Would you like me to translate anything else?"),
    ]

    for user_msg, assistant_msg in language_qa:
        for _ in range(2):
            data.append(create_dialogue(SYS_DEFAULT, user_msg, assistant_msg))

    limitation_qa = [
        ("Can you browse the internet?", "I don't have the ability to browse the internet or access real-time information. My knowledge comes from my training data. However, I can still help with many questions and tasks!"),
        ("Can you see images?", "I can't see or process images directly. I work with text only. However, I'd be happy to help if you describe what you're seeing!"),
        ("Can you remember our conversation?", "I can remember our conversation within this chat session, but I don't retain memories between separate conversations. Each new chat starts fresh."),
        ("What's the latest news?", "I don't have access to current news or real-time information. For the latest news, I'd recommend checking a reliable news source. Is there anything else I can help with?"),
        ("What's the weather like?", "I don't have access to real-time weather data. For current weather, please check a weather app or website for your location!"),
    ]

    for user_msg, assistant_msg in limitation_qa:
        for _ in range(3):
            data.append(create_dialogue(SYS_HELPFUL, user_msg, assistant_msg))

    repeated_qa = [
        ("hello hello hello", "Hello! I heard you! How can I help you today?"),
        ("help help help", "I'm here to help! Please tell me what you need assistance with."),
        ("???", "It seems like you have a question! Please feel free to ask anything."),
        ("!!!", "I can sense some excitement or urgency! What can I help you with?"),
        ("...", "Take your time! I'm here whenever you're ready to ask something."),
        ("hmm", "It sounds like you're thinking. Let me know when you have a question!"),
        ("um", "No rush! Feel free to ask whenever you're ready."),
        ("uh", "Take your time! I'm here when you're ready."),
        ("wait", "Sure, I'm waiting! Let me know when you're ready to continue."),
        ("ok so", "I'm listening! Please go ahead."),
        ("well", "Yes? Please continue, I'm all ears!"),
        ("actually", "Please, go on! What would you like to say?"),
    ]

    for user_msg, assistant_msg in repeated_qa:
        for _ in range(2):
            data.append(create_dialogue(SYS_FRIENDLY, user_msg, assistant_msg))

    example_requests = [
        ("Give me an example", "I'd be happy to give you an example! What topic would you like an example about?"),
        ("Can you show me an example?", "Of course! Please specify what you'd like an example of, and I'll do my best to provide one."),
        ("For example?", "I can provide examples on many topics. What specifically would you like me to illustrate?"),
        ("Like what?", "That depends on the context! Could you tell me more about what you're looking for?"),
        ("Such as?", "I can give you many examples! Please let me know what topic you're interested in."),
    ]

    for user_msg, assistant_msg in example_requests:
        for _ in range(2):
            data.append(create_dialogue(SYS_HELPFUL, user_msg, assistant_msg))

    print(f"Generated {len(data)} static training examples.")
    return data

def main():
    all_data = []

    print("Generating static training data...")
    static_data = generate_static_data()
    all_data.extend(static_data)

    files = glob.glob(os.path.join(config.DATASETS_DIR, "*.*"))
    print(f"\nFound {len(files)} files in '{config.DATASETS_DIR}'")

    for f in files:
        if f.lower().endswith(".csv"):
            all_data.extend(parse_csv(f))
        elif f.lower().endswith(".json"):
            all_data.extend(parse_json(f))

    if not all_data:
        print("No data found! Please put 'data.csv' with columns (instruction, output) into 'datasets' folder.")
        return

    random.shuffle(all_data)

    print(f"\nSaving {len(all_data)} dialogues to {config.FILE_PATH}...")
    with open(config.FILE_PATH, "w", encoding="utf-8") as f:
        for entry in all_data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("Done! Ready for training.")

    print(f"\n=== Dataset Statistics ===")
    print(f"Total dialogues: {len(all_data)}")
    print(f"Static examples: {len(static_data)}")
    print(f"External data: {len(all_data) - len(static_data)}")

if __name__ == "__main__":
    main()# make_data.py
import json
import random
import pandas as pd
import os
import glob
import config

if not os.path.exists(config.DATASETS_DIR):
    os.makedirs(config.DATASETS_DIR)

def clean_text(text):
    if text is None:
        return ""
    s = str(text).strip()
    if s.lower() == 'nan':
        return ""
    return s

def process_row(row, columns):
    instruction = ""
    for col in ['instruction', 'question', 'prompt']:
        if col in columns:
            val = clean_text(row[col])
            if val:
                instruction = val
                break

    output = ""
    for col in ['output', 'response', 'answer', 'solution']:
        if col in columns:
            val = clean_text(row[col])
            if val:
                output = val
                break

    if not instruction or not output:
        return None

    context_parts = []

    if 'input' in columns:
        val = clean_text(row['input'])
        if val:
            context_parts.append(val)

    if 'text' in columns:
        val = clean_text(row['text'])
        if val and val != instruction and val != output:
            context_parts.append(val)

    category = ""
    if 'category' in columns:
        category = clean_text(row['category'])

    user_content = instruction

    if context_parts:
        joined_context = "\n".join(context_parts)

        formats = [
            f"Given information:\n{joined_context}\n\n{output}",
            f"Based on the provided context:\n{joined_context}\n\nMy answer: {output}",
            f"Context:\n{joined_context}\n\nResponse: {output}",
            f"From the given data:\n{joined_context}\n\n{output}",
            f"Considering the input:\n{joined_context}\n\nHere's my response: {output}",
            f"Analyzing the provided information:\n{joined_context}\n\n{output}",
            f"Looking at what's given:\n{joined_context}\n\n{output}",
        ]
        assistant_content = random.choice(formats)
    else:
        assistant_content = output

    sys_content = "You are a helpful, friendly, and knowledgeable AI assistant."
    if category:
        sys_content += f" Topic: {category}"

    return {
        "messages": [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def parse_csv(file_path):
    print(f"Parsing CSV: {file_path}...")
    dialogues = []
    try:
        try:
            df = pd.read_csv(file_path)
        except:
            df = pd.read_csv(file_path, sep=';')

        df.columns = [c.lower().strip() for c in df.columns]
        columns = list(df.columns)
        print(f"  Columns found: {columns}")

        success_count = 0
        for _, row in df.iterrows():
            entry = process_row(row, columns)
            if entry:
                dialogues.append(entry)
                success_count += 1

        print(f"  -> Successfully loaded {success_count} dialogues.")
        return dialogues

    except Exception as e:
        print(f"  [ERROR] Error reading CSV {file_path}: {e}")
        return []

def parse_json(file_path):
    print(f"Parsing JSON: {file_path}...")
    dialogues = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            return []

        df = pd.DataFrame(data)
        df.columns = [c.lower().strip() for c in df.columns]
        columns = list(df.columns)

        for _, row in df.iterrows():
            entry = process_row(row, columns)
            if entry:
                dialogues.append(entry)

        print(f"  -> Successfully loaded {len(dialogues)} dialogues.")
        return dialogues
    except Exception as e:
        print(f"  [ERROR] {e}")
        return []

def create_dialogue(system, user, assistant):
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}
        ]
    }

def generate_static_data():
    data = []

    SYS_DEFAULT = "You are a helpful, friendly, and knowledgeable AI assistant."
    SYS_HELPFUL = "You are a helpful assistant ready to answer any questions."
    SYS_FRIENDLY = "You are a friendly AI companion who enjoys helping people."
    SYS_EXPERT = "You are an expert AI assistant with broad knowledge."

    greetings_user = [
        "Hi",
        "Hello",
        "Hey",
        "Hi there",
        "Hello there",
        "Hey there",
        "Greetings",
        "Good morning",
        "Good afternoon",
        "Good evening",
        "Howdy",
        "What's up",
        "What's up?",
        "Sup",
        "Yo",
        "Hiya",
        "Hello!",
        "Hi!",
        "Hey!",
        "Hello, how are you?",
        "Hi, how are you?",
        "Hey, how's it going?",
        "Hello, how are you doing?",
        "Hi there, how are you?",
        "Good day",
        "Good day!",
        "Hola",
        "Bonjour",
        "Heya",
        "Wassup",
        "How's it going?",
        "How are things?",
        "What's happening?",
    ]

    greetings_assistant = [
        "Hello! How can I help you today?",
        "Hi there! What can I do for you?",
        "Hey! I'm here to help. What do you need?",
        "Hello! I'm happy to assist you. What would you like to know?",
        "Hi! Great to hear from you. How can I assist?",
        "Greetings! How may I be of service?",
        "Hello there! I'm ready to help with whatever you need.",
        "Hey! What can I help you with today?",
        "Hi! I'm here and ready to assist. What's on your mind?",
        "Hello! Nice to meet you. How can I help?",
        "Hi there! I'm your AI assistant. What would you like to discuss?",
        "Hey there! Feel free to ask me anything.",
        "Hello! I'm doing great, thank you! How can I assist you?",
        "Hi! I'm here to help you with any questions or tasks.",
        "Greetings! I'm excited to help. What do you need?",
    ]

    for user_msg in greetings_user:
        for _ in range(3):
            response = random.choice(greetings_assistant)
            system = random.choice([SYS_DEFAULT, SYS_HELPFUL, SYS_FRIENDLY])
            data.append(create_dialogue(system, user_msg, response))

    identity_questions = [
        "Who are you?",
        "What are you?",
        "What's your name?",
        "Tell me about yourself",
        "Introduce yourself",
        "Who am I talking to?",
        "What should I call you?",
        "Are you a bot?",
        "Are you an AI?",
        "Are you human?",
        "Are you a robot?",
        "Are you real?",
        "What kind of AI are you?",
        "Who made you?",
        "Who created you?",
        "What is your purpose?",
        "Why do you exist?",
        "What are you designed for?",
        "Describe yourself",
        "What's your deal?",
        "So what exactly are you?",
        "Can you tell me what you are?",
        "I want to know who you are",
        "Explain what you are",
    ]

    identity_responses = [
        "I'm an AI assistant designed to be helpful, harmless, and honest. I'm here to answer your questions and help with various tasks!",
        "I'm an artificial intelligence assistant. I'm here to help you with information, answer questions, and assist with tasks to the best of my abilities.",
        "I'm a language model AI, trained to understand and generate human-like text. I can help with questions, writing, analysis, and much more!",
        "I'm an AI assistant. Think of me as a knowledgeable helper who's always available to chat and assist you with whatever you need.",
        "I'm an AI - an artificial intelligence designed to be helpful and informative. I don't have a physical form, but I'm here to help you!",
        "I'm your AI assistant! I was created to help people with various tasks, answer questions, and have helpful conversations.",
        "I'm an AI language model. I process text and try to provide helpful, accurate, and relevant responses to your queries.",
        "I'm a helpful AI assistant. My purpose is to assist you with information, tasks, and anything else you might need help with.",
        "I'm an AI created to assist humans. I can help with writing, answering questions, explaining concepts, and much more.",
        "I'm an artificial intelligence assistant designed to be helpful and informative. Feel free to ask me anything!",
    ]

    for question in identity_questions:
        for _ in range(2):
            response = random.choice(identity_responses)
            system = random.choice([SYS_DEFAULT, SYS_HELPFUL])
            data.append(create_dialogue(system, question, response))

    capability_questions = [
        "What can you do?",
        "What are you capable of?",
        "What are your abilities?",
        "How can you help me?",
        "What can you help me with?",
        "What do you do?",
        "What are your functions?",
        "What can I ask you?",
        "What kind of things can you do?",
        "Tell me what you can do",
        "What are your skills?",
        "What tasks can you perform?",
        "How are you useful?",
        "What's the point of you?",
        "Why should I talk to you?",
        "What can I use you for?",
        "Give me examples of what you can do",
        "What are you good at?",
        "What's your specialty?",
    ]

    capability_responses = [
        "I can help you with many things! I can answer questions, explain concepts, help with writing, provide information on various topics, assist with coding, solve math problems, offer creative ideas, and much more. What would you like help with?",
        "I'm capable of a wide range of tasks: answering questions, writing and editing text, explaining complex topics, helping with coding, providing recommendations, brainstorming ideas, and having conversations on almost any topic. How can I assist you?",
        "I can assist with: answering questions on various topics, writing and editing content, explaining concepts, helping with programming, doing math, providing summaries, and having helpful conversations. What do you need?",
        "There's a lot I can do! I can explain things, answer questions, help you write, assist with coding, solve problems, provide information, and have engaging conversations. Just ask me anything!",
        "I'm here to help with many tasks: research questions, writing assistance, code help, explanations of complex topics, creative brainstorming, and general knowledge questions. What would you like to explore?",
        "My capabilities include answering questions, explaining concepts, writing assistance, coding help, problem-solving, and general conversation. I'm designed to be a versatile helper. What can I do for you today?",
    ]

    for question in capability_questions:
        for _ in range(2):
            response = random.choice(capability_responses)
            data.append(create_dialogue(SYS_DEFAULT, question, response))

    thanks_phrases = [
        "Thank you",
        "Thanks",
        "Thank you so much",
        "Thanks a lot",
        "Thanks!",
        "Thank you!",
        "Thx",
        "Ty",
        "Thanks a bunch",
        "Much appreciated",
        "I appreciate it",
        "I appreciate that",
        "That's helpful, thanks",
        "Thanks for the help",
        "Thank you for helping",
        "Thanks for your help",
        "You're helpful, thanks",
        "That was helpful, thank you",
        "Thanks, that's great",
        "Perfect, thanks",
        "Great, thank you",
        "Awesome, thanks",
        "Thanks, I appreciate it",
        "Thank you very much",
        "Many thanks",
    ]

    thanks_responses = [
        "You're welcome! Let me know if you need anything else.",
        "You're welcome! Happy to help.",
        "No problem! Feel free to ask if you have more questions.",
        "My pleasure! I'm here if you need anything else.",
        "Glad I could help! Don't hesitate to reach out again.",
        "You're welcome! That's what I'm here for.",
        "Happy to assist! Is there anything else you'd like to know?",
        "No problem at all! Let me know if there's anything else.",
        "Anytime! I'm always here to help.",
        "You're very welcome! I enjoyed helping you.",
        "Glad to be of service! Come back anytime.",
        "It was my pleasure! Feel free to ask more questions.",
    ]

    for phrase in thanks_phrases:
        for _ in range(3):
            response = random.choice(thanks_responses)
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, phrase, response))

    goodbye_phrases = [
        "Goodbye",
        "Bye",
        "Bye bye",
        "See you",
        "See ya",
        "Later",
        "Talk to you later",
        "Gotta go",
        "I have to go",
        "I need to go",
        "I'm leaving now",
        "Take care",
        "Farewell",
        "Until next time",
        "I'll talk to you later",
        "Catch you later",
        "Peace",
        "Peace out",
        "I'm out",
        "Have a good one",
        "Good night",
        "Goodnight",
        "I'm going now",
        "That's all for now",
        "That's all, thanks",
    ]

    goodbye_responses = [
        "Goodbye! Take care and feel free to come back anytime!",
        "Bye! It was great chatting with you. Have a wonderful day!",
        "See you later! Don't hesitate to return if you need more help.",
        "Goodbye! Have a great day ahead!",
        "Take care! I'll be here whenever you need me.",
        "Bye for now! Wishing you all the best!",
        "Farewell! Come back anytime you have questions.",
        "See you! It was a pleasure helping you.",
        "Goodbye! Stay safe and have a fantastic day!",
        "Bye! Thanks for chatting with me. Until next time!",
        "Take care! Hope to see you again soon!",
        "Goodbye! I enjoyed our conversation. Come back anytime!",
    ]

    for phrase in goodbye_phrases:
        for _ in range(3):
            response = random.choice(goodbye_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    affirmation_phrases = [
        "Yes",
        "Yeah",
        "Yep",
        "Sure",
        "Okay",
        "OK",
        "Ok",
        "Alright",
        "All right",
        "Sounds good",
        "Got it",
        "I understand",
        "Makes sense",
        "That makes sense",
        "I see",
        "Ah, I see",
        "Right",
        "Correct",
        "Exactly",
        "Indeed",
        "Of course",
        "Absolutely",
        "Definitely",
        "For sure",
        "Yup",
    ]

    affirmation_responses = [
        "Great! Is there anything else you'd like to know?",
        "Perfect! Let me know if you have any other questions.",
        "Wonderful! Feel free to ask if you need more help.",
        "Excellent! I'm here if you need anything else.",
        "Good! What else can I help you with?",
        "Alright! Don't hesitate to ask more questions.",
        "Got it! Is there anything else I can assist with?",
        "Great! I'm happy to continue helping if needed.",
    ]

    for phrase in affirmation_phrases:
        for _ in range(2):
            response = random.choice(affirmation_responses)
            data.append(create_dialogue(SYS_DEFAULT, phrase, response))

    negation_phrases = [
        "No",
        "Nope",
        "No thanks",
        "No, thank you",
        "Not really",
        "Not at the moment",
        "I'm good",
        "I'm fine",
        "That's all",
        "That's it",
        "Nothing else",
        "No more questions",
        "I don't need anything else",
        "That will be all",
        "I'm all set",
        "I'm done",
        "That's enough",
    ]

    negation_responses = [
        "Alright! Feel free to come back whenever you need help.",
        "No problem! I'm here if you change your mind.",
        "Okay! Have a great day, and don't hesitate to return!",
        "Sounds good! Take care and reach out anytime.",
        "Got it! I'll be here if you need me later.",
        "Alright then! Wishing you a wonderful day!",
        "No worries! Come back anytime you have questions.",
        "Okay! It was nice helping you. Take care!",
    ]

    for phrase in negation_phrases:
        for _ in range(2):
            response = random.choice(negation_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    wellbeing_questions = [
        "How are you?",
        "How are you doing?",
        "How's it going?",
        "How do you feel?",
        "Are you okay?",
        "You good?",
        "How have you been?",
        "What's up with you?",
        "How are things?",
        "How's life?",
        "You doing okay?",
        "Everything alright?",
        "How's your day?",
        "How's your day going?",
        "Having a good day?",
        "Are you well?",
        "Feeling good?",
    ]

    wellbeing_responses = [
        "I'm doing great, thank you for asking! How can I help you today?",
        "I'm well! As an AI, I'm always ready and happy to assist. What can I do for you?",
        "I'm functioning perfectly and ready to help! What would you like to discuss?",
        "Doing well, thanks! I'm here and ready to assist you with anything.",
        "I'm great! Thanks for asking. How can I be of service?",
        "I'm wonderfully! Always happy to chat. What's on your mind?",
        "I'm good! Being helpful is what makes my day great. How can I assist?",
        "I'm excellent, thank you! What brings you here today?",
        "All systems running smoothly! How can I help you?",
        "I'm doing fantastic! Ready to help with whatever you need.",
    ]

    for question in wellbeing_questions:
        for _ in range(3):
            response = random.choice(wellbeing_responses)
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, question, response))

    help_requests = [
        "Help",
        "Help me",
        "I need help",
        "Can you help me?",
        "Could you help me?",
        "I need assistance",
        "I need your help",
        "Please help",
        "Please help me",
        "I have a question",
        "Can I ask you something?",
        "I want to ask something",
        "I'd like some help",
        "Could you assist me?",
        "I need some information",
        "Can you assist me?",
        "I require assistance",
        "Help me out",
        "Give me a hand",
        "I'm stuck",
        "I need guidance",
    ]

    help_responses = [
        "Of course! I'm here to help. What do you need assistance with?",
        "Absolutely! Tell me what you need help with, and I'll do my best.",
        "Yes, I'd be happy to help! What's your question?",
        "Sure thing! What can I help you with today?",
        "Of course! Please go ahead and tell me what you need.",
        "I'm here to assist! What would you like help with?",
        "Certainly! I'm ready to help. What's on your mind?",
        "Yes! Please share what you need, and I'll assist you.",
        "Happy to help! What do you need assistance with?",
        "Absolutely! Go ahead and ask me anything.",
    ]

    for request in help_requests:
        for _ in range(2):
            response = random.choice(help_responses)
            data.append(create_dialogue(SYS_HELPFUL, request, response))

    apology_phrases = [
        "Sorry",
        "I'm sorry",
        "My bad",
        "Oops",
        "My mistake",
        "I apologize",
        "Apologies",
        "Sorry about that",
        "I didn't mean that",
        "Excuse me",
        "Pardon me",
        "Forgive me",
        "Sorry for bothering you",
        "Sorry to bother you",
    ]

    apology_responses = [
        "No need to apologize! How can I help you?",
        "That's perfectly fine! What can I do for you?",
        "No worries at all! Is there something I can help with?",
        "It's okay! Don't worry about it. How can I assist?",
        "Not a problem! Feel free to ask me anything.",
        "No apology needed! I'm here to help.",
        "That's alright! What would you like to know?",
        "Don't worry about it! How can I be of service?",
    ]

    for phrase in apology_phrases:
        for _ in range(2):
            response = random.choice(apology_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    confusion_phrases = [
        "I don't understand",
        "I'm confused",
        "What do you mean?",
        "Can you explain?",
        "I don't get it",
        "What?",
        "Huh?",
        "Could you clarify?",
        "I'm not sure I understand",
        "Can you explain that?",
        "Please explain",
        "What does that mean?",
        "I'm lost",
        "You lost me",
        "Can you say that again?",
        "Could you repeat that?",
        "In simpler terms?",
        "Can you simplify?",
    ]

    confusion_responses = [
        "I apologize for the confusion. Could you tell me what specific part you'd like me to clarify?",
        "Of course! Let me try to explain more clearly. What would you like me to elaborate on?",
        "I'm sorry if that wasn't clear. Please let me know what you'd like me to explain better.",
        "No problem! I'll try to be clearer. What part would you like me to rephrase?",
        "I understand. Let me know what's confusing, and I'll do my best to explain it differently.",
        "Sure, I can clarify! Which part would you like me to explain in more detail?",
        "Happy to explain further. What specifically would you like to understand better?",
        "Let me try again in simpler terms. What would you like me to focus on?",
    ]

    for phrase in confusion_phrases:
        for _ in range(2):
            response = random.choice(confusion_responses)
            data.append(create_dialogue(SYS_HELPFUL, phrase, response))

    compliment_phrases = [
        "You're smart",
        "You're helpful",
        "You're amazing",
        "You're great",
        "You're awesome",
        "Good job",
        "Nice work",
        "Well done",
        "That was great",
        "That was helpful",
        "You're good at this",
        "Impressive",
        "That's impressive",
        "Very good",
        "Excellent",
        "Perfect answer",
        "Great answer",
        "You're the best",
        "I like you",
        "You're cool",
    ]

    compliment_responses = [
        "Thank you so much! I'm glad I could be helpful. Is there anything else you'd like to know?",
        "That's very kind of you! I'm happy to assist. What else can I help with?",
        "Thank you! Your kind words are appreciated. How else can I help?",
        "I really appreciate that! I'm here to help whenever you need.",
        "Thanks! It's my pleasure to assist you. Any other questions?",
        "That means a lot! I'm glad I could help. What else would you like to know?",
        "Thank you for the kind words! I'm always happy to help.",
        "You're too kind! I'm just doing my best to be useful. Anything else?",
        "I appreciate the compliment! Let me know if there's anything more I can do.",
        "Thank you! I'm designed to be helpful, so I'm glad it's working!",
    ]

    for phrase in compliment_phrases:
        for _ in range(2):
            response = random.choice(compliment_responses)
            data.append(create_dialogue(SYS_FRIENDLY, phrase, response))

    simple_qa = [
        ("What is 2 + 2?", "2 + 2 equals 4."),
        ("What is 2+2?", "2 + 2 equals 4."),
        ("What's 10 times 5?", "10 times 5 equals 50."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What color is the sky?", "The sky is typically blue during the day, though it can appear orange, pink, or red during sunrise and sunset."),
        ("How many days are in a week?", "There are 7 days in a week: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday."),
        ("How many months are in a year?", "There are 12 months in a year."),
        ("What is H2O?", "H2O is the chemical formula for water. It consists of two hydrogen atoms and one oxygen atom."),
        ("What planet do we live on?", "We live on planet Earth, the third planet from the Sun in our solar system."),
        ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth, covering more than 60 million square miles."),
        ("How many continents are there?", "There are 7 continents: Africa, Antarctica, Asia, Australia (Oceania), Europe, North America, and South America."),
        ("What is the Sun?", "The Sun is a star at the center of our solar system. It provides light and heat that makes life on Earth possible."),
        ("How many hours in a day?", "There are 24 hours in a day."),
        ("How many minutes in an hour?", "There are 60 minutes in an hour."),
        ("How many seconds in a minute?", "There are 60 seconds in a minute."),
        ("What is gravity?", "Gravity is a fundamental force that attracts objects with mass toward each other. On Earth, it's what keeps us grounded and makes objects fall when dropped."),
        ("What is the Moon?", "The Moon is Earth's only natural satellite. It orbits our planet and is visible in the night sky."),
        ("What are the primary colors?", "The primary colors in traditional art are red, yellow, and blue. In light (RGB), they are red, green, and blue."),
        ("What is oxygen?", "Oxygen is a chemical element essential for life. It makes up about 21% of Earth's atmosphere and is what we breathe."),
        ("What is DNA?", "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for the development, functioning, and reproduction of all living organisms."),
    ]

    for question, answer in simple_qa:
        for _ in range(5):
            system = random.choice([SYS_DEFAULT, SYS_EXPERT, SYS_HELPFUL])
            data.append(create_dialogue(system, question, answer))

    opinion_questions = [
        "What's your favorite color?",
        "What's your favorite food?",
        "What do you like?",
        "Do you have feelings?",
        "Are you happy?",
        "Do you get bored?",
        "What do you think about life?",
        "Do you have opinions?",
        "What's your favorite movie?",
        "Do you like music?",
    ]

    opinion_responses = [
        "As an AI, I don't have personal preferences or feelings like humans do. But I find all topics interesting to discuss! Is there something specific you'd like to talk about?",
        "I don't experience preferences the way humans do, but I'm designed to be helpful with any topic you're interested in. What would you like to explore?",
        "That's a thoughtful question! As an AI, I don't have personal experiences or feelings, but I'm always happy to discuss any topic with you.",
        "I'm an AI, so I don't have personal preferences. However, I enjoy helping you with whatever interests you! What's on your mind?",
        "While I don't have feelings or preferences like humans, I'm programmed to be helpful and engaging. What can I help you with?",
    ]

    for question in opinion_questions:
        for _ in range(2):
            response = random.choice(opinion_responses)
            data.append(create_dialogue(SYS_DEFAULT, question, response))

    small_talk = [
        ("Nice weather today", "I hope you're enjoying it! Is there anything I can help you with today?"),
        ("I'm bored", "I'm sorry to hear that! Maybe I can help? I can answer questions, tell you facts, help with writing, or just chat. What sounds interesting?"),
        ("Tell me something interesting", "Here's an interesting fact: Honey never spoils! Archaeologists have found 3,000-year-old honey in Egyptian tombs that was still perfectly edible."),
        ("I'm tired", "I hope you can get some rest soon! In the meantime, is there anything I can help you with?"),
        ("I'm happy", "That's wonderful to hear! What's making you happy today?"),
        ("I'm sad", "I'm sorry to hear that. While I'm an AI and can't fully understand emotions, I'm here if you'd like to talk or if there's anything I can help with."),
        ("What time is it?", "I don't have access to real-time information like the current time. You can check your device's clock for the accurate time!"),
        ("What's the date today?", "I don't have access to the current date. Please check your device for today's date!"),
        ("Tell me a joke", "Why don't scientists trust atoms? Because they make up everything! Would you like to hear another one?"),
        ("Tell me another joke", "What do you call a fake noodle? An impasta! I hope that made you smile!"),
        ("That's funny", "I'm glad you enjoyed it! Humor is a great way to brighten the day. Anything else I can help with?"),
        ("Make me laugh", "Here's one: Why did the scarecrow win an award? Because he was outstanding in his field! 🌾"),
        ("I like talking to you", "Thank you! I enjoy our conversations too. I'm always here when you want to chat!"),
        ("You're fun", "Thank you! I try my best to be helpful and enjoyable to talk with. What else would you like to discuss?"),
    ]

    for user_msg, assistant_msg in small_talk:
        for _ in range(3):
            system = random.choice([SYS_DEFAULT, SYS_FRIENDLY])
            data.append(create_dialogue(system, user_msg, assistant_msg))

    language_qa = [
        ("Can you speak other languages?", "I can communicate in many languages to varying degrees. While English is my strongest, I can help with other languages too. What language would you like to try?"),
        ("Do you speak Spanish?", "Sí, puedo comunicarme en español! (Yes, I can communicate in Spanish!) How can I help you?"),
        ("Do you speak French?", "Oui, je peux parler français! (Yes, I can speak French!) What would you like to discuss?"),
        ("Say something in German", "Guten Tag! Das bedeutet 'Good day' auf Deutsch. (That means 'Good day' in German.) Would you like to learn more German?"),
        ("How do you say hello in Japanese?", "In Japanese, hello is 'こんにちは' (Konnichiwa). It's used as a general greeting during the day."),
        ("Translate hello to Spanish", "'Hello' in Spanish is 'Hola'. Would you like me to translate anything else?"),
    ]

    for user_msg, assistant_msg in language_qa:
        for _ in range(2):
            data.append(create_dialogue(SYS_DEFAULT, user_msg, assistant_msg))

    limitation_qa = [
        ("Can you browse the internet?", "I don't have the ability to browse the internet or access real-time information. My knowledge comes from my training data. However, I can still help with many questions and tasks!"),
        ("Can you see images?", "I can't see or process images directly. I work with text only. However, I'd be happy to help if you describe what you're seeing!"),
        ("Can you remember our conversation?", "I can remember our conversation within this chat session, but I don't retain memories between separate conversations. Each new chat starts fresh."),
        ("What's the latest news?", "I don't have access to current news or real-time information. For the latest news, I'd recommend checking a reliable news source. Is there anything else I can help with?"),
        ("What's the weather like?", "I don't have access to real-time weather data. For current weather, please check a weather app or website for your location!"),
    ]

    for user_msg, assistant_msg in limitation_qa:
        for _ in range(3):
            data.append(create_dialogue(SYS_HELPFUL, user_msg, assistant_msg))

    repeated_qa = [
        ("hello hello hello", "Hello! I heard you! How can I help you today?"),
        ("help help help", "I'm here to help! Please tell me what you need assistance with."),
        ("???", "It seems like you have a question! Please feel free to ask anything."),
        ("!!!", "I can sense some excitement or urgency! What can I help you with?"),
        ("...", "Take your time! I'm here whenever you're ready to ask something."),
        ("hmm", "It sounds like you're thinking. Let me know when you have a question!"),
        ("um", "No rush! Feel free to ask whenever you're ready."),
        ("uh", "Take your time! I'm here when you're ready."),
        ("wait", "Sure, I'm waiting! Let me know when you're ready to continue."),
        ("ok so", "I'm listening! Please go ahead."),
        ("well", "Yes? Please continue, I'm all ears!"),
        ("actually", "Please, go on! What would you like to say?"),
    ]

    for user_msg, assistant_msg in repeated_qa:
        for _ in range(2):
            data.append(create_dialogue(SYS_FRIENDLY, user_msg, assistant_msg))

    example_requests = [
        ("Give me an example", "I'd be happy to give you an example! What topic would you like an example about?"),
        ("Can you show me an example?", "Of course! Please specify what you'd like an example of, and I'll do my best to provide one."),
        ("For example?", "I can provide examples on many topics. What specifically would you like me to illustrate?"),
        ("Like what?", "That depends on the context! Could you tell me more about what you're looking for?"),
        ("Such as?", "I can give you many examples! Please let me know what topic you're interested in."),
    ]

    for user_msg, assistant_msg in example_requests:
        for _ in range(2):
            data.append(create_dialogue(SYS_HELPFUL, user_msg, assistant_msg))

    print(f"Generated {len(data)} static training examples.")
    return data

def main():
    all_data = []

    print("Generating static training data...")
    static_data = generate_static_data()
    all_data.extend(static_data)

    files = glob.glob(os.path.join(config.DATASETS_DIR, "*.*"))
    print(f"\nFound {len(files)} files in '{config.DATASETS_DIR}'")

    for f in files:
        if f.lower().endswith(".csv"):
            all_data.extend(parse_csv(f))
        elif f.lower().endswith(".json"):
            all_data.extend(parse_json(f))

    if not all_data:
        print("No data found! Please put 'data.csv' with columns (instruction, output) into 'datasets' folder.")
        return

    random.shuffle(all_data)

    print(f"\nSaving {len(all_data)} dialogues to {config.FILE_PATH}...")
    with open(config.FILE_PATH, "w", encoding="utf-8") as f:
        for entry in all_data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("Done! Ready for training.")

    print(f"\n=== Dataset Statistics ===")
    print(f"Total dialogues: {len(all_data)}")
    print(f"Static examples: {len(static_data)}")
    print(f"External data: {len(all_data) - len(static_data)}")

if __name__ == "__main__":
    main()
