CXX=g++
INCLUDES=-I. -I${EIGEN_PATH}
CXXFLAGS=-O2 -O3 -Wall -std=c++23 $(INCLUDES)
TARGET=main_2RB

all: $(TARGET)
$(TARGET).o: $(TARGET).cpp
	$(CXX) $(CXXFLAGS) -c $(TARGET).cpp -o $(TARGET).o
$(TARGET): $(TARGET).o
	$(CXX) $(TARGET).o -o $(TARGET)
clean:
	rm -f $(TARGET) *.o
#compile_commands.json:
#	$(CXX) $(CXXFLAGS) -M $(TARGET).cpp > compile_commands.json