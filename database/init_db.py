
from database.database import engine, Base
from database.models import Alert, Investigation


def initialize_database():

    Base.metadata.create_all(bind=engine)

    print("Database initialized successfully!")
    print("Tables created:")
    print("- alerts")
    print("- investigations")


if __name__ == "__main__":
    initialize_database()
