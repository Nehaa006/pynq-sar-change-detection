#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>

typedef ap_axiu<8, 1, 1, 1> axis_byte_t;

// Streams `2 * num_pixels` bytes in: first `num_pixels` for PRE, then `num_pixels` for POST.
// Streams `num_pixels` bytes out: binary mask (255 if |post - pre| >= thresh_u8 else 0).
void sar_change_ip(
    hls::stream<axis_byte_t> &in_stream,
    hls::stream<axis_byte_t> &out_stream,
    int num_pixels,
    unsigned char thresh_u8
) {
#pragma HLS INTERFACE axis port=in_stream
#pragma HLS INTERFACE axis port=out_stream
#pragma HLS INTERFACE s_axilite port=num_pixels bundle=CTRL
#pragma HLS INTERFACE s_axilite port=thresh_u8 bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL

    // Max scene/tile buffer supported in BRAM/URAM (adjust to fit your Zynq-7020 BRAM budget)
    const int MAX_PIXELS = 131072; // e.g., up to ~360x360
    static unsigned char pre_buf[MAX_PIXELS];
#pragma HLS BIND_STORAGE variable=pre_buf type=ram_2p impl=bram

    if (num_pixels <= 0 || num_pixels > MAX_PIXELS) {
        return;
    }

    // Phase 1: Read PRE frame
    for (int i = 0; i < num_pixels; i++) {
#pragma HLS PIPELINE II=1
        axis_byte_t pkt = in_stream.read();
        pre_buf[i] = (unsigned char)pkt.data;
    }

    // Phase 2: Stream POST frame, compute difference, and emit change mask
    for (int i = 0; i < num_pixels; i++) {
#pragma HLS PIPELINE II=1
        axis_byte_t in_pkt = in_stream.read();
        unsigned char post_px = (unsigned char)in_pkt.data;
        unsigned char pre_px = pre_buf[i];

        int diff = (int)post_px - (int)pre_px;
        if (diff < 0) {
            diff = -diff;
        }

        unsigned char out_px = (diff >= (int)thresh_u8) ? (unsigned char)255 : (unsigned char)0;

        axis_byte_t out_pkt;
        out_pkt.data = out_px;
        out_pkt.keep = 1;
        out_pkt.strb = 1;
        out_pkt.last = (i == (num_pixels - 1)) ? 1 : 0; // Required so AXI-DMA S2MM completes
        out_stream.write(out_pkt);
    }
}