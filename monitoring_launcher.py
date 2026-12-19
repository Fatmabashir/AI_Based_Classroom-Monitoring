
import multiprocessing
import time


# Start speech monitoring
def run_speech(stop_event, course, topic):

    from COMPLETE_Lecture_AI_Monitoring import run_monitoring

    run_monitoring(stop_event, course, topic)


# Start vision monitoring
def run_vision(stop_event):

    from visual_monitor import main

    main(stop_event)


# Launch both modules
def main():

    course = input("Enter Course Name: ").strip()
    topic = input("Enter Lecture Topic: ").strip()

    stop_event = multiprocessing.Event()

    speech_process = multiprocessing.Process(
        target=run_speech,
        args=(stop_event, course, topic),
        name="Speech Monitoring"
    )

    vision_process = multiprocessing.Process(
        target=run_vision,
        args=(stop_event,),
        name="Vision Monitoring"
    )

    print("\nStarting Combined Classroom Monitoring...\n")

    speech_process.start()
    vision_process.start()

    try:

        # Keep both modules running together
        while speech_process.is_alive() or vision_process.is_alive():
            time.sleep(0.2)

        # If either module stops, signal the other module
        stop_event.set()

    except KeyboardInterrupt:

        print("\nStopping both monitoring modules...")
        stop_event.set()

    finally:

        # Wait for both modules to save their reports
        speech_process.join()
        vision_process.join()

        print("\nBoth monitoring processes have stopped.")


if __name__ == "__main__":

    multiprocessing.freeze_support()
    main()
