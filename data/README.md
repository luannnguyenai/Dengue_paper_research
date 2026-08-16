# Expected private source files

The raw spreadsheets are not distributed. Authorized users should place them in `data/raw/` with the following filenames:

- `Hanh chinh.xlsx`
- `Tien can.xls`
- `Bẹnh su.xlsx`
- `Lam sang luc vào NC.xls`
- `CLS trước NV.xls`
- `Dien tien LS 10N dau.xls`
- `Rx 10N dau.xls`
- `CLS 10N dau cua benh.xls`
- `Rx N11-20.xls`
- `CLS N11-N20.xls`
- `Rx từ N21.xls`
- `CLS từ N21.xls`
- `Tóm tắt XV.xls`

Legacy `.xls` files are read with the included lightweight BIFF reader when a converted `.xlsx` copy is not available. Optional converted files may be placed in `data/converted/` using the same stem and an `.xlsx` extension.

`Tóm tắt XV.xls` is used to construct outcome labels only; its final-state fields are not candidate predictors.
