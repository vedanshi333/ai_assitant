import os
import time
import requests

# simple test client for the Flask assistant

def main():
    url = "http://localhost:3000/chat"
    msgs = [
        "Hello, what is this document about?",
        "Can you summarize the key points from page 5?",
    ]

    for m in msgs:
        print(f"Sending: {m}")
        resp = requests.post(url, json={"message": m})
        if resp.ok:
            print("Assistant:", resp.json().get('response'))
        else:
            print("Error", resp.status_code, resp.text)
        time.sleep(1)

if __name__ == '__main__':
    main()