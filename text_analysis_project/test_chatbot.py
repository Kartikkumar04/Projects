from q7_hybrid_chatbot import HybridChatbot

def main():
    print("🤖 Chatbot initialized!")
    bot = HybridChatbot()
    print("Type 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ('quit', 'exit'):
            print("Bot: Bye! Have a great day 🌟")
            break
            
        response = bot.respond(user_input)
        print(f"Bot: {response}")
        print(f"Source: {bot.performance_metrics['last_source']}")
        print("-" * 40)

if __name__ == "__main__":
    main()
