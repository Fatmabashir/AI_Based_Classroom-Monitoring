"""Thread-safe in-memory state for speech monitoring events."""
from threading import Lock
from datetime import datetime


class SpeechStore:
    def __init__(self):
        self.lock = Lock()
        self.state = {
            'status': 'not_started', 'course': '', 'topic': '',
            'events': [], 'latest': None,
        }

    def start(self, course, topic):
        with self.lock:
            self.state = {
                'status': 'running', 'course': course, 'topic': topic,
                'events': [], 'latest': None,
            }

    def append(self, event):
        with self.lock:
            item = dict(event)
            item.setdefault('Timestamp', datetime.now().strftime('%H:%M:%S'))
            self.state['events'].append(item)
            self.state['latest'] = item
            self.state['status'] = 'running'

    def end(self):
        with self.lock:
            self.state['status'] = 'stopped'

    def get(self):
        with self.lock:
            return {
                **self.state,
                'events': [dict(x) for x in self.state['events']],
                'latest': dict(self.state['latest']) if self.state['latest'] else None,
            }


speech_store = SpeechStore()
