CC      = gcc
CFLAGS  = -fopenmp
TARGET  = openmp
SRC     = openmp.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(SRC) $(CFLAGS) -o $(TARGET)

clean:
	rm -f $(TARGET)