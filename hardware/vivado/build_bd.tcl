set bd_name "sar_overlay_bd"
create_bd_design $bd_name

# Add exported HLS IP repository if present
set ip_repo_dir [file normalize "../hls/ip_export"]
if {[file exists $ip_repo_dir]} {
    set_property ip_repo_paths $ip_repo_dir [current_project]
    update_ip_catalog
}

# 1. ZYNQ7 Processing System
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7_0
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} [get_bd_cells ps7_0]

set_property -dict [list \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
] [get_bd_cells ps7_0]

# 2. AXI DMA (Simple DMA mode, no Scatter-Gather)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_m_axi_mm2s_data_width {64} \
    CONFIG.c_m_axis_mm2s_tdata_width {8} \
    CONFIG.c_s_axis_s2mm_tdata_width {8} \
    CONFIG.c_m_axi_s2mm_data_width {64} \
    CONFIG.c_mm2s_burst_size {256} \
    CONFIG.c_s2mm_burst_size {256} \
] [get_bd_cells axi_dma_0]

# 3. HLS IP instance (adjust VLNV if your exported IP version/vendor differs)
set hls_vlnv [get_ipdefs -all *sar_change_ip*]
if {[llength $hls_vlnv] > 0} {
    create_bd_cell -type ip -vlnv [lindex $hls_vlnv 0] sar_change_ip_0
} else {
    puts "WARNING: sar_change_ip not found in IP catalog yet. Add your exported HLS IP and connect in_stream/out_stream/s_axilite."
}

# 4. AXI Interconnects & Processor System Reset
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {/ps7_0/FCLK_CLK0} Clk_slave {/ps7_0/FCLK_CLK0} Master {/ps7_0/M_AXI_GP0} Slave {/axi_dma_0/S_AXI_LITE} intc_ip {New AXI Interconnect} master_apm {0}} [get_bd_cells axi_dma_0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {/ps7_0/FCLK_CLK0} Clk_slave {/ps7_0/FCLK_CLK0} Master {/axi_dma_0/M_AXI_MM2S} Slave {/ps7_0/S_AXI_HP0} intc_ip {New AXI SmartConnect} master_apm {0}} [get_bd_cells ps7_0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {/ps7_0/FCLK_CLK0} Clk_slave {/ps7_0/FCLK_CLK0} Master {/axi_dma_0/M_AXI_S2MM} Slave {/ps7_0/S_AXI_HP0} intc_ip {New AXI SmartConnect} master_apm {0}} [get_bd_cells ps7_0]

# Connect AXI-Stream if sar_change_ip_0 was instantiated
if {[llength [get_bd_cells sar_change_ip_0]] > 0} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {/ps7_0/FCLK_CLK0} Clk_slave {/ps7_0/FCLK_CLK0} Master {/ps7_0/M_AXI_GP0} Slave {/sar_change_ip_0/s_axilite_CTRL} intc_ip {/ps7_0_axi_periph} master_apm {0}} [get_bd_cells sar_change_ip_0]
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins sar_change_ip_0/in_stream]
    connect_bd_intf_net [get_bd_intf_pins sar_change_ip_0/out_stream] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
    connect_bd_net [get_bd_pins ps7_0/FCLK_CLK0] [get_bd_pins sar_change_ip_0/ap_clk]
    connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] [get_bd_pins sar_change_ip_0/ap_rst_n]
}

assign_bd_address
validate_bd_design
save_bd_design