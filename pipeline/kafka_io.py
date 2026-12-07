import os
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic
from .core import RAW, READY, DLQ, MODEL_SIGNALS, canonical


def bootstrap():
    # Allow the default local Kafka or a broker override via an environment
    # variable when running in Docker/production.
    return os.getenv('KAFKA_BOOTSTRAP', 'localhost:9092')


def init_topics():
    # Create topics idempotently: an existing topic is skipped so the init
    # command can be re-run safely after a container restart.
    admin = AdminClient({'bootstrap.servers': bootstrap()})
    current = admin.list_topics(timeout=20).topics
    topics = [NewTopic(t, num_partitions=1, replication_factor=1,
                       config={'retention.ms':str(7 * 86400_000)})
              for t in (RAW, READY, DLQ, MODEL_SIGNALS)
              if t not in current]
    if not topics:
        print('all required topics already exist', flush=True)
        return
    for name, result in admin.create_topics(topics).items():
        # result.result() waits for real broker confirmation, avoiding reporting init success
        # while the topic-creation request is still pending or has failed.
        result.result(30)
        print('created topic', name, flush=True)


class Sender:
    def __init__(self):
        # Idempotence and acks=all prioritize not losing messages. The delivery callback
        # stores errors so flush() can turn asynchronous errors into synchronous exceptions.
        self.producer = Producer({'bootstrap.servers':bootstrap(), 'enable.idempotence':True,
                                  'acks':'all', 'delivery.timeout.ms':30000})
        self.errors = []

    def delivered(self, error, message):
        # The callback is invoked by librdkafka after the broker confirms or rejects the
        # message; only errors are kept since a successful message needs nothing more stored.
        if error:
            self.errors.append(str(error))

    def send(self, topic, key, value):
        # canonical() produces a stable JSON payload before handing it to Kafka. poll(0)
        # gives the producer a chance to process callbacks without blocking the calling thread.
        self.producer.produce(topic, key=key, value=canonical(value), on_delivery=self.delivered)
        self.producer.poll(0)

    def flush(self):
        # flush waits for every buffered message. Both the count of unsent messages and delivery
        # errors must be reported upward so the caller does not mark the data as done.
        remaining = self.producer.flush(35)
        if remaining or self.errors:
            errors, self.errors = self.errors, []
            raise RuntimeError(f'Kafka delivery not confirmed: {remaining}; {errors}')
