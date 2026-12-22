.PHONY: all fw hashes clean

all fw:
	$(MAKE) -C fw

hashes:
	$(MAKE) -C fw hashes

clean:
	$(MAKE) -C fw clean
