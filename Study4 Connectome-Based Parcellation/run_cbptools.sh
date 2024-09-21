
#!/bin/bash

cbptools create --config cbptool_configuration.yaml --workdir ../results/HCP/

cd ../results/HCP/

snakemake --cores 60
