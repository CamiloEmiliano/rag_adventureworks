\set ON_ERROR_STOP on

DO $$
BEGIN
    IF (
        SELECT count(*)
        FROM information_schema.tables
        WHERE table_schema IN ('person', 'humanresources', 'production', 'sales')
          AND table_type = 'BASE TABLE'
    ) <> 12 THEN
        RAISE EXCEPTION 'Expected 12 AdventureWorks demo tables';
    END IF;

    IF (SELECT count(*) FROM humanresources.employee) <> 8 THEN
        RAISE EXCEPTION 'Expected 8 employee records';
    END IF;

    IF (SELECT count(*) FROM sales.salesorderheader) <> 60 THEN
        RAISE EXCEPTION 'Expected 60 sales order headers';
    END IF;

    IF (SELECT count(*) FROM sales.salesorderdetail) <> 180 THEN
        RAISE EXCEPTION 'Expected 180 sales order detail records';
    END IF;

    IF EXISTS (
        SELECT
            header.territoryid,
            detail.productid
        FROM sales.salesorderheader AS header
        JOIN sales.salesorderdetail AS detail
            ON detail.salesorderid = header.salesorderid
        WHERE extract(year FROM header.orderdate) IN (2012, 2013)
          AND detail.productid IN (1001, 1002, 1003)
        GROUP BY
            header.territoryid,
            detail.productid
        HAVING count(*) < 20
    ) THEN
        RAISE EXCEPTION 'A benchmark territory-product pair has fewer than 20 order lines';
    END IF;

    IF (
        SELECT count(*)
        FROM (
            SELECT
                header.territoryid,
                detail.productid
            FROM sales.salesorderheader AS header
            JOIN sales.salesorderdetail AS detail
                ON detail.salesorderid = header.salesorderid
            WHERE extract(year FROM header.orderdate) IN (2012, 2013)
              AND detail.productid IN (1001, 1002, 1003)
            GROUP BY
                header.territoryid,
                detail.productid
        ) AS pairs
    ) <> 9 THEN
        RAISE EXCEPTION 'Expected nine benchmark territory-product pairs';
    END IF;
END
$$;

SELECT
    count(*) AS employees_hired_in_2012
FROM humanresources.employee
WHERE extract(year FROM hiredate) = 2012;

SELECT
    territory.name AS territory_name,
    product.name AS product_name,
    count(*) AS total_order_lines,
    sum(
        CASE
            WHEN extract(year FROM header.orderdate) = 2012 THEN detail.orderqty
            ELSE 0
        END
    ) AS units_sold_2012,
    sum(
        CASE
            WHEN extract(year FROM header.orderdate) = 2013 THEN detail.orderqty
            ELSE 0
        END
    ) AS units_sold_2013
FROM sales.salesorderheader AS header
JOIN sales.salesorderdetail AS detail
    ON detail.salesorderid = header.salesorderid
JOIN sales.salesterritory AS territory
    ON territory.territoryid = header.territoryid
JOIN production.product AS product
    ON product.productid = detail.productid
WHERE extract(year FROM header.orderdate) IN (2012, 2013)
  AND detail.productid IN (1001, 1002, 1003)
GROUP BY
    territory.name,
    product.name
ORDER BY
    territory.name,
    product.name;
