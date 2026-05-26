from openai import OpenAI

# Initialize the client
client = OpenAI(api_key="")

try:
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",  # or "gpt-4o"
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        max_tokens=10,
    )
    print("✅ OpenAI key is working!")
    print("Response:", response.choices[0].message.content)

except Exception as e:
    print(f"⚠️ Some error occurred: {e}")
