#include <cstdio>
#include <vector>
#include <ap_axi_sdata.h>
#include <hls_stream.h>

typedef ap_axiu<8, 1, 1, 1> axis_byte_t;

void sar_change_ip(
    hls::stream<axis_byte_t> &in_stream,
    hls::stream<axis_byte_t> &out_stream,
    int num_pixels,
    unsigned char thresh_u8
);

int main() {
    const int H = 16;
    const int W = 16;
    const int N = H * W;
    const unsigned char THRESH = 50;

    std::vector<unsigned char> pre(N, 100);
    std::vector<unsigned char> post(N, 105);

    // Inject a synthetic changed block
    for (int r = 4; r < 8; r++) {
        for (int c = 4; c < 8; c++) {
            post[r * W + c] = 210; // diff = 110 >= 50
        }
    }

    hls::stream<axis_byte_t> in_s("in_stream");
    hls::stream<axis_byte_t> out_s("out_stream");

    for (int i = 0; i < N; i++) {
        axis_byte_t p;
        p.data = pre[i];
        p.keep = 1;
        p.strb = 1;
        p.last = 0;
        in_s.write(p);
    }
    for (int i = 0; i < N; i++) {
        axis_byte_t p;
        p.data = post[i];
        p.keep = 1;
        p.strb = 1;
        p.last = (i == N - 1) ? 1 : 0;
        in_s.write(p);
    }

    sar_change_ip(in_s, out_s, N, THRESH);

    int errors = 0;
    int last_count = 0;
    for (int i = 0; i < N; i++) {
        axis_byte_t o = out_s.read();
        if (o.last) {
            last_count++;
        }
        int diff = (int)post[i] - (int)pre[i];
        if (diff < 0) diff = -diff;
        unsigned char expected = (diff >= THRESH) ? 255 : 0;
        if ((unsigned char)o.data != expected) {
            errors++;
        }
    }

    if (last_count != 1) {
        std::printf("ERROR: Expected TLAST once, got %d\n", last_count);
        errors++;
    }

    if (errors == 0) {
        std::printf("PASS: All %d pixels matched expected change mask with proper TLAST.\n", N);
        return 0;
    } else {
        std::printf("FAIL: %d errors found.\n", errors);
        return 1;
    }
}