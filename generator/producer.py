import json
import time

from kafka import KafkaProducer
from generation import generate_transactions


def main():
    producer = KafkaProducer(
        bootstrap_servers=['127.0.0.1:9092'],
        key_serializer=lambda key: key.encode('utf-8'),
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode('utf-8'),
        acks='all',
    )

    transactions = generate_transactions(rows=None, completion_order=True)
    print('Transaction streaming started...')

    try:
        for transaction in transactions:
            result = producer.send(
                'upi_transactions',
                key=transaction['sender_bank'],
                value=transaction,
            )
            metadata = result.get(timeout=30)
            print(transaction['transaction_id'], transaction['sender_bank'],
                  'Partition:', metadata.partition, 'Offset:', metadata.offset)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print('Producer stopped.')
    finally:
        producer.close()


if __name__ == '__main__':
    main()
