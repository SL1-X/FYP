from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.inspection import inspect

# Base,ORMBase
Base = declarative_base()


# 
class BaseModel(Base):
    # ,
    __abstract__ = True

    # python
    def to_dict(self, exclude=[], **kwargs):
        #  ["password_hash"]
        result = {}
        # 
        mapper = inspect(self.__class__)
        # 
        for column in mapper.columns:
            # 
            col_name = column.name
            if col_name in exclude:
                continue
            # 
            value = getattr(self, col_name, None)
            # value,isoformat
            if hasattr(value, "isoformat"):
                result[col_name] = value.isoformat() if value else None
            else:
                result[col_name] = value
        return result

    def __repr__(self):
        # __repr_fields__,
        if hasattr(self, "__repr_fields__"):
            fields = getattr(self, "__repr_fields__")
            attrs = ", ".join(f"{field}={getattr(self,field,None)}" for field in fields)
        else:
            attrs = f"id={getattr(self,'id',None)}"
        return f"<{self.__class__.__name__}({attrs})>"
