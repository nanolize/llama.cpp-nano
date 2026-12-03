#include "llama-io.h"

void llama_io_write_i::write_string(const std::string & str) {
    const uint32_t n = str.size();
    write(&n, sizeof(n));
    write(str.data(), n);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t n;
    read(&n, sizeof(n));
    std::string buf(n, '\0');
    read(&buf[0], n);
    str = std::move(buf);
}
