"""
Your AI service streams one latency measurement in milliseconds after each prediction.
Write a generator function rolling_average(latencies, window_size) that yields the
average of the most recent window_size measurements after each prediction.

1- While the window is filling, average the measurements received so far.
2- Process the input in one pass. Use O(window_size) extra memory and O(1) work per measurement.
3- If window_size <= 0, raise ValueError before reading any measurements.
"""

from collections import deque
from collections.abc import Iterator


def rolling_average(latencies, window_size) -> Iterator[float]:

    if window_size <= 0:
        raise ValueError("Window size must be greater than 0")

    # deque stands for "Double-Ended Queue". Unlike a Python list, it allows to insert and remove elements from both ends (pop, append, popleft, appendleft)
    # A deque is particularly useful for implementing sliding windows, FIFO queues, and streaming data pipelines.
    window_values = deque()

    for latency in latencies:

        # Remove the oldest measurement if the window is full
        if len(window_values) == window_size:
            window_values.popleft()

        # Add the new measurement
        window_values.append(latency)

        # Calculate and yield the average
        yield sum(window_values) / len(window_values)


if __name__ == "__main__":

    latencies = iter([100, 400, 100, 400, 100])

    print(list(rolling_average(latencies, 3)))
