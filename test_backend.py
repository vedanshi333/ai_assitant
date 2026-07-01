#!/usr/bin/env python3
"""
Integration test for assistant backend.
Requires: backend running at localhost:3000, requests lib.
"""
import requests
import json
import time
import sys

BASE_URL = 'http://localhost:3000'

def test_health():
    try:
        resp = requests.get(f'{BASE_URL}/health', timeout=5)
        print(f'✅ Health: {resp.status_code} - chunks={resp.json().get("chunks", "?")}')
        return resp.ok
    except Exception as e:
        print(f'❌ Health: {e}')
        return False

def test_chat(message):
    try:
        resp = requests.post(f'{BASE_URL}/chat',
                            json={'message': message},
                            headers={'Content-Type': 'application/json'},
                            timeout=30)
        print(f'Chat "{message}": {resp.status_code}')
        if resp.ok:
            data = resp.json()
            print(f'  Response: {data["response"][:200]}...')
            return True, data["response"]
        return False, None
    except Exception as e:
        print(f'❌ Chat error: {e}')
        return False, None

def test_reset():
    print('Testing reset...')
    # Chat1
    ok1, resp1 = test_chat('test message 1')
    time.sleep(1)
    
    # Reset
    try:
        r = requests.post(f'{BASE_URL}/reset', timeout=5)
        print(f'Reset: {r.status_code}')
    except Exception as e:
        print(f'Reset error: {e}')
    
    time.sleep(1)
    
    # Chat2 - no reference to msg1
    ok2, resp2 = test_chat('test message 2')
    if ok2 and 'test message 1' not in resp2.lower():
        print('✅ Reset cleared history')
    else:
        print('⚠️ Reset may not have cleared history')

if __name__ == '__main__':
    print('= Backend Integration Tests =\n')
    if not test_health():
        print('\n❌ Backend not running? Start with: python assistant/assistant.py')
        sys.exit(1)
    
    print()
    test_chat('What is this document about?')
    test_chat('Tell me about revenue or financials.')
    
    print()
    test_reset()
    
    print('\n✅ Tests complete!')
