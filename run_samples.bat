@echo off
python run_check.py --cad sample_data\front\FG_00.png --mask sample_data\front\Mask_00_00__1_.jpg --json sample_data\front\0000.json --real sample_data\front\BG_00.webp sample_data\front\BG_00_TestImage.png sample_data\front\BG_00_TestImage2.png sample_data\front\BG_00_TestImage3.webp --out results\front
python run_check.py --cad sample_data\back\FG_00__1_.png --mask sample_data\back\Mask_00_00__3_.jpg --json sample_data\back\0000__1_.json --real sample_data\back\BG_00__1_.png --out results\back
pause
