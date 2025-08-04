"""
Task 2: Speech-to-Text System
------------------------------
This script converts speech from an audio file to text using SpeechRecognition.
Input: Audio file (.wav format recommended)
Output: Transcribed text
"""

import speech_recognition as sr

def convert_speech_to_text(audio_path):
    """
    Converts the given audio file to text using Google's Speech Recognition API.
    """
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(audio_path) as source:
            print("Listening to audio...")
            audio_data = recognizer.record(source)

            print("Converting speech to text...")
            text = recognizer.recognize_google(audio_data)
            return text

    except sr.UnknownValueError:
        return "Speech Recognition could not understand the audio."
    except sr.RequestError:
        return "Could not request results from the service."
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    # Replace 'audio.wav' with your audio file
    AUDIO_FILE = "audio.wav"
    print("Transcription:\n", convert_speech_to_text(AUDIO_FILE))
